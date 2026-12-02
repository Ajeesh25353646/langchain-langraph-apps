import type { Metadata } from "next";
import { Suspense } from "react";

import { CustomerStudio } from "@/components/chat/CustomerStudio";

export const metadata: Metadata = {
  title: "Customer studio",
};

export default function CustomerPage() {
  return (
    <Suspense fallback={<div className="page-loading">Loading your support workspace…</div>}>
      <CustomerStudio />
    </Suspense>
  );
}
