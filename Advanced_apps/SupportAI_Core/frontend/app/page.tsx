import type { Metadata } from "next";
import { connection } from "next/server";

import { CustomerStudio } from "@/components/chat/CustomerStudio";

export const metadata: Metadata = {
  title: "Customer studio",
};

export default async function CustomerPage({ searchParams }: PageProps<"/">) {
  await connection();
  const { ticket } = await searchParams;
  return <CustomerStudio initialTicketId={typeof ticket === "string" ? ticket : null} />;
}
