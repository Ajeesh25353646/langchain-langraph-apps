import { redirect } from "next/navigation";

export default async function OperationsRedirect({
  searchParams,
}: PageProps<"/operations">) {
  const { ticket } = await searchParams;
  const initialTicketId = typeof ticket === "string" && ticket ? ticket : null;
  redirect(
    initialTicketId
      ? `/monitoring?ticket=${encodeURIComponent(initialTicketId)}`
      : "/monitoring",
  );
}
