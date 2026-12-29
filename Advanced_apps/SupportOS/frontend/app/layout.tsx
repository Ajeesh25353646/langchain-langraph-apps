import type { Metadata } from "next";
import { IBM_Plex_Mono, Sora, Source_Sans_3 } from "next/font/google";

import "./globals.css";

const sora = Sora({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-sora",
});

const sourceSans = Source_Sans_3({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-source-sans",
});

const plexMono = IBM_Plex_Mono({
  weight: "500",
  subsets: ["latin"],
  display: "swap",
  variable: "--font-plex-mono",
});

export const metadata: Metadata = {
  title: {
    default: "SupportOS — Customer support, coordinated",
    template: "%s · SupportOS",
  },
  description:
    "A customer support workspace with visible multi-agent orchestration and human oversight.",
};

const extensionAttributeCleanup = String.raw`(function(){
  var names = ["bis_skin_checked", "bis_register"];
  var processed = /^__processed_[a-f0-9-]+__$/i;
  function strip(element) {
    if (!element || element.nodeType !== 1) return;
    for (var i = 0; i < names.length; i += 1) element.removeAttribute(names[i]);
    var attributes = element.attributes;
    for (var i = attributes.length - 1; i >= 0; i -= 1) {
      if (processed.test(attributes[i].name)) element.removeAttribute(attributes[i].name);
    }
  }
  function stripTree(root) {
    strip(root);
    if (!root.querySelectorAll) return;
    var elements = root.querySelectorAll("*");
    for (var i = 0; i < elements.length; i += 1) strip(elements[i]);
  }
  stripTree(document.documentElement);
  var observer = new MutationObserver(function(records) {
    for (var i = 0; i < records.length; i += 1) {
      var record = records[i];
      if (record.type === "attributes") {
        strip(record.target);
      } else {
        for (var j = 0; j < record.addedNodes.length; j += 1) stripTree(record.addedNodes[j]);
      }
    }
  });
  observer.observe(document, { childList: true, subtree: true, attributes: true });
  window.setTimeout(function() { observer.disconnect(); }, 5000);
})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sora.variable} ${sourceSans.variable} ${plexMono.variable}`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: extensionAttributeCleanup }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
