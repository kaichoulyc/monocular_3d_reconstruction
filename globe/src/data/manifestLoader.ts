import type { Manifest } from "../types/manifest";

export function resolveAssetUrl(
  relativePath: string,
  baseUrl: string = import.meta.env.BASE_URL,
): string {
  const cleanPath = relativePath.replace(/^(?:\.\/|\/)+/, "");
  const trimmedBase = baseUrl.trim();
  const normalizedBase =
    trimmedBase === ""
      ? "./"
      : trimmedBase.endsWith("/")
        ? trimmedBase
        : `${trimmedBase}/`;
  return `${normalizedBase}${cleanPath}`;
}

export async function loadManifest(
  relativePath = "data/manifest.json",
): Promise<Manifest> {
  const url = resolveAssetUrl(relativePath);
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch manifest (${response.status}): ${url}`);
  }
  const data = (await response.json()) as Partial<Manifest>;
  if (
    data.version !== 1 ||
    !data.default_view ||
    !Array.isArray(data.places) ||
    !Array.isArray(data.arcs)
  ) {
    throw new Error("Invalid globe manifest schema.");
  }
  return data as Manifest;
}
