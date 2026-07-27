import type { Metadata } from "next";
import "./globals.css";

const deploymentHost =
  process.env.VERCEL_PROJECT_PRODUCTION_URL ??
  process.env.VERCEL_URL ??
  "localhost:3000";
const deploymentProtocol = deploymentHost.startsWith("localhost")
  ? "http"
  : "https";

export const metadata: Metadata = {
  metadataBase: new URL(`${deploymentProtocol}://${deploymentHost}`),
  title: "Оцифровка советских геологических карт",
  description:
    "Интерактивный PoC: 627 GIS-полигонов, OCR геологических индексов, JSON и честные метрики accuracy-v4.",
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
      "Рабочий прототип автоматической оцифровки советской геологической карты L-42.",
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
      "Интерактивный PoC автоматической оцифровки советской геологической карты.",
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
