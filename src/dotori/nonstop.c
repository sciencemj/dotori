// The CPU's side of a pass in which the GPU never stops (see turbo.py). One thread waits for the
// numbers of the experts that each layer chose, finds or fetches them, and answers with their slots;
// others read from the SSD. None of them needs Python, which may be busy with something else while
// the GPU waits.
//
// The box is memory that the GPU and this thread share, a row of numbers for each layer:

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

enum {
  ASKED = 0,       // the number of the pass, once the layer's choice stands in IDS
  GUESSED = 32,    // the same for GUESS
  ANSWERED = 64,   // the same for SLOTS
  FAILED = 96,     // in the first row only: the pass that is given up, by the GPU or by this side
  IDS = 128,       // experts the layer chose
  SLOTS = 192,     // where they are
  HERE = 256,      // for each expert of the layer: 1 if it is in memory, or on its way
  GUESS = 1024,    // how much each word will want each expert of the next layer (floats)
  ROW = 2048,
  EXPERTS = 256,   // at most
  CHOSEN = 64,     // at most, by all words together
  READERS = 8,
  PARTS = 6,       // of an expert: weight, scales, biases of gate and up in one, then of down
  QUEUE = 4096,
};
const int32_t layout[] = {ASKED, GUESSED, ANSWERED, FAILED, IDS, SLOTS, HERE, GUESS, ROW, EXPERTS, CHOSEN};

enum { READY, WANTED, COMING, BROKEN };         // what a slot holds
enum { FINE = 0, GIVEN_UP = -1, SILENT = -2 };  // how a pass ended; above 0: an error of the SSD

typedef struct { int slot[QUEUE]; unsigned first, end; } Queue;

typedef struct {
  // of the pool in engine.py, which has them while this side rests
  int layers, experts, slots, file;
  uint8_t *part[PARTS];
  size_t size[PARTS], whole;
  int32_t *who;    // for each slot the expert in it (layer * experts + number), or -1
  uint64_t *used;  // and when it was used last
  _Atomic uint32_t *box;

  int32_t *where;  // for each expert its slot, or -1
  _Atomic int *state;
  uint64_t clock;
  pthread_mutex_t lock;
  pthread_cond_t work, start, end;
  Queue now, later;  // what a layer waits for, and what was only guessed
  int closing, running;
  pthread_t reader[READERS], server;
  // the pass
  uint32_t turn;
  int words, run;
  float clear;  // see CLEAR in engine.py; infinite: nothing is read ahead
  _Atomic int stop;
  int result;
  int64_t missing, waited;
} Side;

static uint64_t nanoseconds(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static uint32_t look(_Atomic uint32_t *at) { return atomic_load_explicit(at, memory_order_acquire); }

// ---- the SSD

static int put(Side *s, Queue *q, int slot) {
  pthread_mutex_lock(&s->lock);
  int room = q->end - q->first < QUEUE;
  if (room) q->slot[q->end++ % QUEUE] = slot;
  pthread_cond_signal(&s->work);
  pthread_mutex_unlock(&s->lock);
  return room;
}

static int fetch(Side *s, int slot) {
  // in the file: gate (weight, scales, biases), up (the same), down (the same)
  struct iovec to[9];
  for (int k = 0; k < 3; k++) {
    uint8_t *at = s->part[k] + s->size[k] * slot;
    size_t half = s->size[k] / 2;
    to[k] = (struct iovec){at, half};
    to[k + 3] = (struct iovec){at + half, half};
    to[k + 6] = (struct iovec){s->part[k + 3] + s->size[k + 3] * slot, s->size[k + 3]};
  }
  ssize_t got;
  do got = preadv(s->file, to, 9, (off_t)s->who[slot] * s->whole);
  while (got < 0 && errno == EINTR);
  return got == (ssize_t)s->whole;
}

static void *read_on(void *side) {
  Side *s = side;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  for (;;) {
    pthread_mutex_lock(&s->lock);
    while (!s->closing && s->now.first == s->now.end && s->later.first == s->later.end)
      pthread_cond_wait(&s->work, &s->lock);
    if (s->closing) return pthread_mutex_unlock(&s->lock), NULL;
    Queue *q = s->now.first != s->now.end ? &s->now : &s->later;
    int slot = q->slot[q->first++ % QUEUE], wanted = WANTED;
    pthread_mutex_unlock(&s->lock);
    // A slot may stand in both queues; the first one to come takes it.
    if (!atomic_compare_exchange_strong(&s->state[slot], &wanted, COMING)) continue;
    int good = fetch(s, slot);
    atomic_store_explicit(&s->state[slot], good ? READY : BROKEN, memory_order_release);
  }
}

// ---- the pool

static int busy(Side *s, int slot) {
  int state = atomic_load_explicit(&s->state[slot], memory_order_acquire);
  return state == WANTED || state == COMING;
}

static void here(Side *s, int expert, uint32_t is) {
  _Atomic uint32_t *row = s->box + (expert / s->experts) * ROW;
  atomic_store_explicit(row + HERE + expert % s->experts, is, memory_order_relaxed);
}

// The slot that was not used for the longest time, emptied.
static int room(Side *s) {
  int best = -1;
  for (int i = 0; i < s->slots; i++)
    if ((best < 0 || s->used[i] < s->used[best]) && !busy(s, i)) best = i;
  if (best >= 0 && s->who[best] >= 0) {
    s->where[s->who[best]] = -1;
    here(s, s->who[best], 0);
    s->who[best] = -1;
  }
  return best;
}

// Finds the experts, and begins to read those that are not here. Gives how many that were.
static int place(Side *s, int layer, const uint32_t *ids, int count, Queue *q, uint32_t *slots) {
  int missing = 0, first = layer * s->experts;
  for (int i = 0; i < count; i++)  // first of all, so that none of them has to leave for another
    if (s->where[first + ids[i]] >= 0) s->used[s->where[first + ids[i]]] = ++s->clock;
  for (int i = 0; i < count; i++) {
    int expert = first + ids[i], slot = s->where[expert];
    int state = slot < 0 ? BROKEN : atomic_load_explicit(&s->state[slot], memory_order_acquire);
    if (state == BROKEN) {
      if (slot < 0 && (slot = room(s)) < 0) return -1;
      s->who[slot] = expert;
      s->where[expert] = slot;
      s->used[slot] = ++s->clock;
      here(s, expert, 1);
      missing++;
      atomic_store_explicit(&s->state[slot], WANTED, memory_order_release);
      if (!put(s, q, slot)) {  // cannot be read now: as if it had failed
        atomic_store_explicit(&s->state[slot], BROKEN, memory_order_release);
        if (slots) return -1;
      }
    } else if (state == WANTED && slots) {
      put(s, q, slot);  // it was a guess, and now it is needed: to the front
    }
    if (slots) slots[i] = slot;
  }
  return missing;
}

// Reads ahead what the next layer will probably choose; as `Engine.expect`.
static void expect(Side *s, int layer) {
  const float *scores = (const float *)(s->box + layer * ROW + GUESS);
  for (int w = 0; w < s->words; w++, scores += s->experts) {
    float best[CHOSEN + 1];
    uint32_t ids[CHOSEN + 1], clear = 0;
    int n = 0;
    for (int e = 0; e < s->experts; e++) {  // the first `run` + 1, in order
      if (n > s->run && !(scores[e] > best[n - 1])) continue;
      int at = n > s->run ? n - 1 : n++;
      for (; at > 0 && scores[e] > best[at - 1]; at--) best[at] = best[at - 1], ids[at] = ids[at - 1];
      best[at] = scores[e], ids[at] = e;
    }
    while ((int)clear < s->run && best[clear] > best[n - 1] + s->clear) clear++;
    place(s, layer + 1, ids, clear, &s->later, NULL);
  }
}

// ---- a pass

// Waits until `a` (gives 1) or `b` (gives 2) has the number of the pass.
static int until(Side *s, _Atomic uint32_t *a, _Atomic uint32_t *b) {
  uint64_t end = nanoseconds() + 5000000000;
  for (;;) {
    for (int i = 0; i < 64; i++) {
      if (look(a) == s->turn) return 1;
      if (b && look(b) == s->turn) return 2;
      __asm__ volatile("isb");  // about 10 ns
    }
    if (atomic_load(&s->stop) || look(s->box + FAILED) == s->turn) return GIVEN_UP;
    if (nanoseconds() > end) return SILENT;
  }
}

static int pass(Side *s) {
  int count = s->words * s->run, got;
  _Atomic uint32_t *guess = NULL;  // of the layer before, not looked at yet
  for (int i = 0; i < s->layers; i++) {
    _Atomic uint32_t *row = s->box + i * ROW;
    while ((got = until(s, row + ASKED, guess)) == 2) {
      expect(s, i - 1);
      guess = NULL;
    }
    if (got < 0) return got;
    uint32_t ids[CHOSEN], slots[CHOSEN];
    for (int k = 0; k < count; k++)
      if ((ids[k] = look(row + IDS + k)) >= (uint32_t)s->experts) return GIVEN_UP;
    int missing = place(s, i, ids, count, &s->now, slots);
    if (missing < 0) return EAGAIN;
    guess = s->clear < INFINITY && i + 1 < s->layers ? row + GUESSED : NULL;
    if (missing && guess) {  // there is time to look at it
      if ((got = until(s, guess, NULL)) < 0) return got;
      expect(s, i);
      guess = NULL;
    }
    uint64_t from = nanoseconds();
    for (int k = 0; k < count; k++)
      while (busy(s, slots[k])) __asm__ volatile("isb");
    s->waited += nanoseconds() - from;
    s->missing += missing;
    for (int k = 0; k < count; k++) {
      if (atomic_load_explicit(&s->state[slots[k]], memory_order_acquire) == BROKEN) return EIO;
      atomic_store_explicit(row + SLOTS + k, slots[k], memory_order_relaxed);
    }
    atomic_store_explicit(row + ANSWERED, s->turn, memory_order_release);
  }
  return FINE;
}

static void *serve(void *side) {
  Side *s = side;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  pthread_mutex_lock(&s->lock);
  for (;;) {
    while (!s->closing && !s->running) pthread_cond_wait(&s->start, &s->lock);
    if (s->closing) return pthread_mutex_unlock(&s->lock), NULL;
    pthread_mutex_unlock(&s->lock);
    int result = pass(s);
    // The GPU must not wait for what will not come.
    if (result) atomic_store_explicit(s->box + FAILED, s->turn, memory_order_release);
    pthread_mutex_lock(&s->lock);
    s->result = result;
    s->running = 0;
    pthread_cond_broadcast(&s->end);
  }
}

// ---- for turbo.py

void side_close(Side *s) {
  atomic_store(&s->stop, 1);
  pthread_mutex_lock(&s->lock);
  while (s->running) pthread_cond_wait(&s->end, &s->lock);
  s->closing = 1;
  pthread_cond_broadcast(&s->work);
  pthread_cond_broadcast(&s->start);
  pthread_mutex_unlock(&s->lock);
  for (int i = 0; i < READERS; i++) pthread_join(s->reader[i], NULL);
  pthread_join(s->server, NULL);
  free(s->where);
  free(s->state);
  free(s);
}

Side *side_open(int layers, int experts, int slots, int file, uint8_t **part, const size_t *size,
                int32_t *who, uint64_t *used, void *box) {
  Side *s = calloc(1, sizeof *s);
  if (!s) return NULL;
  *s = (Side){.layers = layers, .experts = experts, .slots = slots, .file = file, .who = who, .used = used, .box = box};
  for (int k = 0; k < PARTS; k++) s->part[k] = part[k], s->size[k] = size[k], s->whole += size[k];
  s->where = malloc(sizeof(int32_t) * layers * experts);
  s->state = calloc(slots, sizeof *s->state);
  if (!s->where || !s->state) return free(s->where), free(s->state), free(s), NULL;
  pthread_mutex_init(&s->lock, NULL);
  pthread_cond_init(&s->work, NULL);
  pthread_cond_init(&s->start, NULL);
  pthread_cond_init(&s->end, NULL);
  int bad = pthread_create(&s->server, NULL, serve, s);
  for (int i = 0; i < READERS; i++) bad |= pthread_create(&s->reader[i], NULL, read_on, s);
  if (bad) abort();  // not even nine threads: nothing else would work either
  return s;
}

// Takes the pool over: `who` and `used` say what is in it, and nothing is on its way.
void side_take(Side *s) {
  for (int i = 0; i < s->layers * s->experts; i++) s->where[i] = -1, here(s, i, 0);
  s->clock = 0;
  for (int i = 0; i < s->slots; i++) {
    atomic_store(&s->state[i], READY);
    if (s->used[i] > s->clock) s->clock = s->used[i];
    if (s->who[i] >= 0) s->where[s->who[i]] = i, here(s, s->who[i], 1);
  }
}

// Gives it back: waits for what is on its way, and forgets what could not be read.
void side_give(Side *s) {
  for (int i = 0; i < s->slots; i++) {
    while (busy(s, i)) usleep(20);
    if (atomic_load(&s->state[i]) == BROKEN) s->who[i] = -1;
  }
}

void side_begin(Side *s, uint32_t turn, int words, int run, float clear) {
  pthread_mutex_lock(&s->lock);
  s->turn = turn, s->words = words, s->run = run, s->clear = clear;
  s->missing = s->waited = 0;
  atomic_store(&s->stop, 0);
  s->running = 1;
  pthread_cond_signal(&s->start);
  pthread_mutex_unlock(&s->lock);
}

// After the GPU has ended, or to give the pass up: how it went.
int side_end(Side *s, int stop, int64_t *missing, int64_t *waited) {
  if (stop) atomic_store(&s->stop, 1);
  pthread_mutex_lock(&s->lock);
  while (s->running) pthread_cond_wait(&s->end, &s->lock);
  pthread_mutex_unlock(&s->lock);
  *missing = s->missing, *waited = s->waited;
  if (!s->result && look(s->box + FAILED) == s->turn) return GIVEN_UP;
  return s->result;
}
