import { NextRequest, NextResponse } from "next/server";

// Server-side proxy for the review queue: the admin key stays on the server, never in the browser.
const API = process.env.API_INTERNAL_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function forward(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  if (path[0] !== "review") return NextResponse.json({ detail: "Not found" }, { status: 404 });

  const headers: Record<string, string> = { "X-Admin-Key": process.env.ADMIN_API_KEY ?? "" };
  const type = req.headers.get("content-type");
  if (type) headers["content-type"] = type;

  const res = await fetch(`${API}/${path.join("/")}${req.nextUrl.search}`, {
    method: req.method,
    headers,
    body: req.method === "GET" ? undefined : await req.text(),
    cache: "no-store",
  });
  return new NextResponse(await res.text(), {
    status: res.status,
    headers: { "content-type": res.headers.get("content-type") ?? "application/json" },
  });
}

export { forward as GET, forward as POST };
