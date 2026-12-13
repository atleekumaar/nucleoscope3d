import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET() {
  const apiUrl = process.env.API_URL;
  if (!apiUrl) {
    return NextResponse.json({
      web: "ok",
      api: "unbound (local static mode)",
    });
  }

  try {
    const res = await fetch(new URL("/health", apiUrl), { cache: "no-store" });
    const data = await res.json();
    return NextResponse.json({ web: "ok", api: data });
  } catch (err) {
    return NextResponse.json(
      { web: "ok", api: "unreachable", detail: String(err) },
      { status: 502 }
    );
  }
}
