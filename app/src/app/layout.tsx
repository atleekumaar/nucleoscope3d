import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NucleoScope3D | Quantitative 3D Nuclear Instance Segmentation",
  description:
    "Resource-efficient 3D nuclear instance segmentation, boundary-aware watershed, and interactive WebGL microscopy workstation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
