import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "RAG Sandbox",
  description: "Independent RAG engineering and learning workbench.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
