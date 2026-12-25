// When does the GPU work for this process? Every Metal command buffer is asked for the time it was handed over, begun
// and finished, on the clock of Python's perf_counter. timeline.py builds and loads this.
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <objc/runtime.h>
#import <stdatomic.h>

enum { MOST = 1 << 20 };
static double spans[MOST][3];  // seconds: handed over, begun, finished
static atomic_int count;
static void (*commit)(id, SEL);

static double seconds(void) {
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * 1e-9 * base.numer / base.denom;
}

static void spy(id<MTLCommandBuffer> buffer, SEL name) {
    int i = atomic_fetch_add(&count, 1);
    if (i < MOST) {
        spans[i][0] = seconds();
        [buffer addCompletedHandler:^(id<MTLCommandBuffer> b) {
          spans[i][1] = b.GPUStartTime;
          spans[i][2] = b.GPUEndTime;
        }];
    }
    commit(buffer, name);
}

int start(void) {
    id<MTLCommandBuffer> b = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod([b class], @selector(commit));
    commit = (void (*)(id, SEL))method_setImplementation(m, (IMP)spy);
    return commit != NULL;
}
int taken(void) { return count < MOST ? count : MOST; }
double *all(void) { return &spans[0][0]; }
