import { forward } from "@/lib/forward";

export async function POST(request: Request) {
  return forward("/answer", request);
}
