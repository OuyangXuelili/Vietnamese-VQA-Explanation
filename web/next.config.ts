import type { NextConfig } from "next";

const api = process.env.VQA_API_URL ?? "http://127.0.0.1:17881";
const parsed = new URL(api);
if (
  !["localhost", "127.0.0.1"].includes(parsed.hostname) ||
  parsed.protocol !== "http:"
) {
  throw new Error("VQA_API_URL phải là API HTTP trên localhost");
}
const config: NextConfig = {
  poweredByHeader: false,
  experimental: { proxyTimeout: 240_000, proxyClientMaxBodySize: "10mb" },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${api}/api/:path*` }];
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "X-Frame-Options", value: "DENY" },
        ],
      },
    ];
  },
};
export default process.env.VQA_STATIC_EXPORT === "1"
  ? { output: "export", poweredByHeader: false }
  : config;
