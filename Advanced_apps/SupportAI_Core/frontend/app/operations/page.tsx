import type { Metadata } from "next";
import { Suspense } from "react";

import { OperationsDashboard } from "@/components/operations/OperationsDashboard";

export const metadata: Metadata = {
  title: "Operations",
};

export default function OperationsPage() {
  return (
    <Suspense fallback={<div className="page-loading">Loading ticket operations…</div>}>
      <OperationsDashboard />
    </Suspense>
  );
}
