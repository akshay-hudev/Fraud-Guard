import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";

import { SiteHeader } from "@/components/site-header";
import { REPO_URL, TAG_URL } from "@/lib/site";

import "./globals.css";

const sans = Geist({ variable: "--font-sans", subsets: ["latin"] });
const mono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "FraudGuard", template: "%s · FraudGuard" },
  description:
    "Provider-level healthcare fraud scoring: gradient boosting on provider aggregates and shared-patient graph features, with SHAP explanations and drift monitoring.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-background focus:px-3 focus:py-2 focus:shadow"
        >
          Skip to content
        </a>
        <SiteHeader />
        <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10">
          {children}
        </main>
        <footer className="text-muted-foreground border-t text-xs">
          <div className="mx-auto flex max-w-6xl flex-wrap justify-between gap-2 px-4 py-4 sm:px-6">
            <span>
              Synthetic data only. Scores are a research demonstration, not an accusation of fraud.
            </span>
            <span>
              <a className="underline underline-offset-2 hover:text-foreground" href={REPO_URL}>
                Repository
              </a>{" "}
              ·{" "}
              <a className="underline underline-offset-2 hover:text-foreground" href={TAG_URL}>
                Manuscript snapshot (hiss-submission-v2)
              </a>
            </span>
          </div>
        </footer>
      </body>
    </html>
  );
}
