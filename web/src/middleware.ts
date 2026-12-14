import { NextRequest, NextResponse } from "next/server";

// Optional basic auth for the review queue. Enabled when ADMIN_PASSWORD is set (user name: admin).
export function middleware(req: NextRequest) {
  const password = process.env.ADMIN_PASSWORD;
  if (!password) return NextResponse.next();

  const header = req.headers.get("authorization") ?? "";
  if (header.startsWith("Basic ")) {
    const [user, ...rest] = atob(header.slice(6)).split(":");
    if (user === "admin" && rest.join(":") === password) return NextResponse.next();
  }
  return new NextResponse("Authentication required", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="Tessera review"' },
  });
}

export const config = { matcher: ["/review/:path*", "/api/admin/:path*"] };
