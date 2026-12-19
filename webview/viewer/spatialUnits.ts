/** Distances are normalized to mm only for declared NIfTI spatial units. */
export function spatialLabel(header: { xyzt_units: number } | null, name = ''): string {
  if (/\.mrcs?$/i.test(name)) return 'Å';
  if (/\.np[yz]$/i.test(name)) return 'vox';
  const units = (header?.xyzt_units ?? 0) & 7;
  return units >= 1 && units <= 3 ? 'mm' : 'unit';
}
