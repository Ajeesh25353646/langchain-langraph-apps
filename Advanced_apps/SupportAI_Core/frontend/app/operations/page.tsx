import type { Metadata } from "next";
import { connection } from "next/server";

import { OperationsDashboard } from "@/components/operations/OperationsDashboard";

export const metadata: Metadata = {
  title: "Operations",
};

export default async function OperationsPage({ searchParams }: PageProps<"/operations">) {
  await connection();
  const { ticket } = await searchParams;
  const initialTicketId = typeof ticket === "string" ? ticket : null;
  return (
    <OperationsDashboard
      key={initialTicketId ?? "no-ticket"}
      initialTicketId={initialTicketId}
    />
  );
}
