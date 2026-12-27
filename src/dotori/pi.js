// The part of `dotori pi` that runs inside pi: this model, and the command /turbo. See pi.py.
export default function (pi) {
  const provider = JSON.parse(process.env.DOTORI_PI);

  async function turbo(how) {
    const answer = await fetch(`${provider.baseUrl}/turbo`, {
      method: how ? "POST" : "GET",
      headers: {
        Authorization: `Bearer ${process.env.DOTORI_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: how ? JSON.stringify({ turbo: how }) : undefined,
    });
    const said = await answer.json();
    if (!answer.ok) throw new Error(said.error.message);
    return said;
  }

  const NAMES = { on: "turbo mode on", extreme: "extreme turbo mode on" };
  const show = (said, ctx) => ctx.ui.setStatus("dotori", NAMES[said.turbo]);

  pi.registerProvider("dotori", provider);

  pi.on("session_start", async (_event, ctx) => {
    try {
      show(await turbo(), ctx);
    } catch {
      // an older dotori that runs already: /turbo then says so
    }
  });

  pi.registerCommand("turbo", {
    description: "Turbo mode of dotori: on, extreme, off, or what it is now",
    getArgumentCompletions: (start) => {
      // Not a word that is all there: Enter would choose it from the list, and not send it.
      const ways = ["on", "extreme", "off"].filter((how) => how.startsWith(start) && how !== start);
      return ways.length ? ways.map((how) => ({ value: how, label: how })) : null;
    },
    handler: async (args, ctx) => {
      try {
        const said = await turbo(args.trim());
        show(said, ctx);
        ctx.ui.notify(said.message, "info");
      } catch (error) {
        ctx.ui.notify(`Turbo mode: ${error.message}`, "error");
      }
    },
  });
}
