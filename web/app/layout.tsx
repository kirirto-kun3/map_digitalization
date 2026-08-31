import type { Metadata } from "next";
import "./globals.css";

const configuredUrl = process.env.NEXT_PUBLIC_SITE_URL;
const deploymentHost =
  process.env.VERCEL_PROJECT_PRODUCTION_URL ??
  process.env.VERCEL_URL ??
  "localhost:3000";
const metadataBase = configuredUrl
  ? new URL(configuredUrl)
  : new URL(
      `${deploymentHost.startsWith("localhost") ? "http" : "https"}://${deploymentHost}`,
    );

export const metadata: Metadata = {
  metadataBase,
  title: "Оцифровка советских геологических карт",
  description:
    "Загрузите бумажную карту и получите автоматический векторный черновик, SVG и открываемый в QGIS GeoJSON — с bbox или в локальных пиксельных координатах.",
  applicationName: "Map Digitization",
  keywords: [
    "оцифровка карт",
    "GIS",
    "GeoJSON",
    "геологическая карта",
    "OCR",
    "machine learning",
  ],
  openGraph: {
    type: "website",
    locale: "ru_RU",
    title: "Бумажная карта становится GIS-данными",
    description:
      "Загрузка карт, автоматическая сегментация, векторный черновик и проверенный пример L-42.",
    images: [
      {
        url: "/og.png",
        width: 1768,
        height: 909,
        alt: "Оцифровка советских карт: скан, сегментация и GeoJSON",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Бумажная карта становится GIS-данными",
    description:
      "Загрузите карту и получите автоматический векторный черновик для проверки.",
    images: ["/og.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ru">
      <body>{children}</body>
    </html>
  );
}
