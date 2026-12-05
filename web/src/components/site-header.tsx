"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { cn } from "@/lib/utils";
import { REPO_URL } from "@/lib/site";

const NAV = [
  { href: "/", label: "Model" },
  { href: "/score", label: "Score a provider" },
  { href: "/batch", label: "Batch" },
  { href: "/drift", label: "Drift" },
];

export function SiteHeader() {
  const pathname = usePathname();
  return (
    <header className="border-b bg-background">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-8 gap-y-2 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-baseline gap-2 font-semibold tracking-tight">
          <span className="text-lg">FraudGuard</span>
          <span className="text-muted-foreground text-xs font-normal">provider risk scoring</span>
        </Link>
        <nav aria-label="Main" className="-mx-2 flex flex-1 flex-wrap items-center gap-1 text-sm">
          {NAV.map((item) => {
            const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "rounded-md px-2 py-1.5 transition-colors hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring",
                  active ? "text-foreground font-medium underline decoration-primary decoration-2 underline-offset-8" : "text-muted-foreground",
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
        <a href={REPO_URL} className="text-muted-foreground text-sm hover:text-foreground" rel="noreferrer">
          Source on GitHub
        </a>
      </div>
    </header>
  );
}
