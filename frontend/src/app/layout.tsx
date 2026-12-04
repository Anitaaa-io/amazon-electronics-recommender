import type { Metadata } from "next";
import Navbar from "@/components/Navbar";
import Footer from "@/components/Footer";
import "./globals.css";

export const metadata: Metadata = {
  title: "Amazon Electronics Recommender | AI Multi-Stage Recommendation Engine",
  description:
    "Production-grade ML Recommendation System powered by Implicit ALS Collaborative Filtering, Semantic Dense Embeddings, Logistic Ranking, and MMR Diversity.",
  keywords: [
    "Amazon Electronics",
    "Recommendation System",
    "Collaborative Filtering",
    "Machine Learning",
    "FastAPI",
    "Next.js",
  ],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#0b0f19] text-slate-100 flex flex-col antialiased selection:bg-amber-500 selection:text-slate-950">
        <Navbar />
        <main className="flex-1 w-full">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
