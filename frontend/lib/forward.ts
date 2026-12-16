const AGENT = process.env.AGENT_URL ?? "http://127.0.0.1:8000";

/** Pass a request on to the Python agent and stream its answer back as it comes. */
export async function forward(path: string, request: Request): Promise<Response> {
  try {
    const answer = await fetch(AGENT + path, {
      method: "POST",
      headers: { "Content-Type": request.headers.get("content-type") ?? "" },
      body: await request.text(),
    });
    return new Response(answer.body, {
      status: answer.status,
      headers: { "Content-Type": answer.headers.get("content-type") ?? "application/json", "Cache-Control": "no-store" },
    });
  } catch {
    return Response.json({ detail: "The agent is not running. Start it with: python -m api.server" }, { status: 503 });
  }
}
