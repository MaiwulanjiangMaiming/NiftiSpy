import { createHash } from 'crypto';
import { hostname } from 'os';
import * as vscode from 'vscode';

/** Stable across proxy restarts, without exposing remote paths in cache keys. */
export function remoteIdentity(uri: vscode.Uri): string {
  return createHash('sha256')
    .update(JSON.stringify([hostname(), uri.toString()]))
    .digest('hex');
}

/** A broken forwarding service must not keep a slice preview waiting forever. */
export async function forwardProxyUrl(url: string, entryId: string, signal: AbortSignal) {
  let timer: NodeJS.Timeout | undefined;
  let cancel: () => void = () => {};
  const host = { url: 'niftispy://host/file/' + entryId, hostOnly: true };
  if (signal.aborted) return host;
  try {
    const fallback = new Promise<typeof host>((resolve) => {
      cancel = () => resolve(host);
      timer = setTimeout(cancel, 3000);
      signal.addEventListener('abort', cancel, { once: true });
    });
    return await Promise.race([
      fallback,
      Promise.resolve(vscode.env.asExternalUri(vscode.Uri.parse(url))).then((uri) => ({
        url: uri.toString(),
        hostOnly: false,
      })),
    ]);
  } catch {
    return host;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
  }
}
