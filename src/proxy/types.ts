import type * as vscode from 'vscode';
import type { NiiHeader } from '../nifti/headerParser';

/** One file exposed by the local proxy, plus lazily built caches. */
export interface FileEntry {
  uri: vscode.Uri;
  dataUri: vscode.Uri;
  separateImg: boolean;
  id: string;
  webviewId?: string;
  loadId?: string;
  headerStamp?: string;
  stale?: boolean;
  notified?: boolean;
  gzipController?: AbortController;
  responses?: Set<import('http').ServerResponse>;
  size?: number;
  dataCache?: Uint8Array;
  lastAccess?: number;
  headerCache?: NiiHeader;
  /**
   * Header supplied by a host-side format parser (npy/npz/nrrd/...).
   * The proxy never tries to parse these files as NIfTI; it reuses this
   * header for /header, /slice, /preview and /lod.
   */
  hostHeader?: NiiHeader;
  previewBinaryCache?: Buffer;
  sliceCache?: Map<string, import('./planeBatch').CachedPlane>;
  sliceBatches?: Map<string, import('./planeBatch').SliceBatchJob>;
  lodCache?: Map<number, { header: NiiHeader; data: Float32Array; timestamp: number }>;
  pendingLoad?: {
    promise: Promise<{ rawData: Uint8Array; header: NiiHeader | null }>;
    controller: AbortController;
    users: number;
  };
  gzipIndex?: import('../io/gzipIndex').GzipIndex;
  gzipScan?: import('../io/gzipScan').GzipScanSession;
  unpackPath?: string;
  sourceStamp?: string;
}

/** Wire metadata for native 8/16-bit slice payloads. */
export interface RawSliceMeta {
  dtype: number;
  slope: number;
  inter: number;
}

/** HTTP and virtual URIs can have nonempty fsPath even though they are not local files. */
export function localFilePath(uri: vscode.Uri): string {
  return uri.scheme === 'file' || uri.scheme === 'vscode-remote' ? uri.fsPath : '';
}
