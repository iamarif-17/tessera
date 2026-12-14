import type { Metadata, Viewport } from "next";
import { Providers } from "@/components/Providers";
import { Sidebar } from "@/components/Sidebar";
import "./globals.css";

export const metadata: Metadata = {
  title: "Tessera",
  description: "Upload a product photo and title. Get the category and attributes, with honest confidence.",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        {/* App Router: head links in the root layout load on every page, so the pages-router rule does not apply. */}
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600&family=DM+Sans:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap"
        />
      </head>
      <body>
        <Providers>
          <div className="flex h-screen">
            <Sidebar />
            {children}
          </div>
        </Providers>
      </body>
    </html>
  );
}
