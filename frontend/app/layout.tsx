import type { Metadata } from "next";
import { Anek_Latin } from "next/font/google";
import "./globals.css";

const anek = Anek_Latin({ subsets: ["latin", "latin-ext"], variable: "--font-anek" });

export const metadata: Metadata = {
  title: "BusBuddy: find a bus",
  description: "Tell BusBuddy where and when, and it finds real buses in India.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // Browser extensions add attributes to <html> before React loads (e.g. data-nextraise-extension).
    // This only ignores attribute differences on this one element, not on the page inside it.
    <html lang="en" className={anek.variable} suppressHydrationWarning>
      <body className="flex min-h-dvh flex-col bg-white font-sans text-ink antialiased">{children}</body>
    </html>
  );
}
