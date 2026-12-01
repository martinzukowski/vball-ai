import type { Metadata } from "next";
import { Barlow_Condensed, Bebas_Neue, Inter } from "next/font/google";
import Link from "next/link";

import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

// Header, sports-poster style: tall condensed caps for the wordmark, condensed caps for links.
const bebas = Bebas_Neue({
  variable: "--font-bebas",
  subsets: ["latin"],
  weight: "400",
});
const barlow = Barlow_Condensed({
  variable: "--font-barlow",
  subsets: ["latin"],
  weight: "500",
});

export const metadata: Metadata = {
  title: "VBall",
  description: "Volleyball video analysis",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${bebas.variable} ${barlow.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">
        <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
          <nav className="font-condensed mx-auto flex h-16 w-full max-w-6xl items-center gap-8 px-4 text-[17px] font-medium uppercase tracking-[0.06em]">
            <Link
              href="/"
              className="font-wordmark text-[32px] leading-none tracking-[0.04em] text-brand hover:text-brand-hover"
            >
              VBall
            </Link>
            <Link href="/videos" className="text-slate-500 hover:text-slate-900">
              Videos
            </Link>
            <Link href="/account" className="ml-auto text-slate-500 hover:text-slate-900">
              Account
            </Link>
          </nav>
        </header>
        {children}
      </body>
    </html>
  );
}
