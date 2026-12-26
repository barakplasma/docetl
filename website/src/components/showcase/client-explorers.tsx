"use client";

import React from "react";
import dynamic from "next/dynamic";
import { Loader2 } from "lucide-react";

const loading = () => (
  <div className="flex items-center justify-center p-8 text-gray-600">
    <Loader2 className="h-6 w-6 animate-spin mr-2" /> Loading Explorer...
  </div>
);

// Next.js allows `ssr: false` only inside client components.
export const RfiResponseExplorer = dynamic(
  () => import("@/components/showcase/rfi-response-explorer"),
  { ssr: false, loading }
);

export const SystemPromptsExplorer = dynamic(
  () => import("@/components/showcase/system-prompts-explorer"),
  { ssr: false, loading }
);

export const EpsteinEmailExplorer = dynamic(
  () => import("@/components/showcase/epstein-email-explorer"),
  { ssr: false, loading }
);

export const LeaseContractExplorer = dynamic(
  () => import("@/components/showcase/lease-contract-explorer"),
  { ssr: false, loading }
);
