import { errorMessage } from '../../src/errors';
import { registrationAffine, validAffine, detectOrientation } from '../../src/nifti/affine';
import type { NiiHeader } from '../../src/nifti/headerParser';
import type { TypedArray, VolumeImage } from './types';

interface RegProgressMessage {
  phase?: string;
  pct?: number;
}

interface RegResultMessage {
  alignM?: number[];
  cost?: number;
  costMode?: string;
  durationMs?: number;
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dy: number;
  dz: number;
  orientation?: NiiHeader['orientation'];
  srow_x: number[];
  srow_y: number[];
  srow_z: number[];
  tplData: ArrayBuffer;
  tplMax: number;
  tplMin: number;
  tplName: string;
}

interface RegLaunchOptions {
  mode: string;
  name?: string;
  bytes?: number | Uint8Array | ArrayBuffer;
  requestId?: number;
}
interface RegInitMessage extends RegLaunchOptions {
  type: string;
  tplName?: string;
  template?: Uint8Array;
  moving?: {
    data: ArrayBuffer;
    datatype: number;
    littleEndian: boolean;
    slope: number;
    inter: number;
    dims: number[];
    srow_x: number[];
    srow_y: number[];
    srow_z: number[];
  };
  templateVolume?: {
    data: ArrayBuffer;
    dims: number[];
    srow_x: number[];
    srow_y: number[];
    srow_z: number[];
  };
}

export interface RegistrationHost {
  getImages(): VolumeImage[];
  getActiveIndex(): number;
  getTimeIndex?(): number;
  getHeader(): NiiHeader | null;
  getVolumeData(): TypedArray | null;
  isFullVolumeLoaded(): boolean;
  ensureFullVolume(): Promise<boolean>;
  ensureImage(index: number, priority: 'active' | 'background', reason: 'user' | 'auto'): Promise<void>;
  getComparedImage(which: 0 | 1): VolumeImage | null;
  getCompareIndices(): { a: number; b: number };
  setCompareIndices(a: number, b: number): void;
  enterCompareOverlayUI(): void;
  clearCompareCaches(): void;
  showToast(text: string): void;
  postMessage(message: Record<string, unknown>): void;
  getRegWorkerUrl(): string | undefined;
  getCachedRegWorkerUrl(): string | undefined;
  setCachedRegWorkerUrl(url: string): void;
}

function registrationFrame(image: VolumeImage, time: number) {
  const { header: h, data } = image;
  if (!h || !data) throw new Error('Registration requires the full image');
  const [srow_x, srow_y, srow_z] = registrationAffine(h);
  const count = h.nx * h.ny * h.nz;
  const frame = (h.nt || 1) > 1 ? time : 0;
  const start = count * frame;
  if (!Number.isSafeInteger(start) || start < 0 || frame >= (h.nt || 1) || start + count > data.length) {
    throw new Error('Selected timepoint is not loaded');
  }
  const floats = new Float32Array(count);
  for (let i = 0; i < count; i++) floats[i] = data[start + i] * (image.slope || 1) + (image.inter || 0);
  return { data: floats.buffer, dims: [h.nx, h.ny, h.nz], srow_x, srow_y, srow_z };
}

// Keep exact reference identity even when two directories contain equal
// basenames. A removed reference must not stay alive via the moving image.
const references = new WeakMap<NonNullable<VolumeImage['align']>, WeakSet<VolumeImage>>();
const templates = new WeakSet<VolumeImage>();

export function matchesAlignmentReference(img: VolumeImage, ref: VolumeImage | null | undefined): boolean {
  if (!img.align || !ref) return false;
  const reference = references.get(img.align);
  if (reference) return reference.has(ref);
  // Legacy records only contain the display name.
  const stem = (name: string) => name.replace(/\.nii(\.gz)?$/i, '');
  return stem(img.align.ref) === stem(ref.name);
}

/** Registration/align worker lifecycle and result application. */
export class RegistrationController {
  constructor(private readonly host: RegistrationHost) {}

  private regWorker: Worker | null = null;
  private regBusy = false;
  private generation = 1;
  private regSource: VolumeImage | null = null;
  private regTime = 0;
  private pendingTemplate: 'mni' | 'custom' | null = null;
  // Which flow produced the running registration: 'register' aligns the active
  // image to an MNI/custom template; 'align' aligns one compared image onto the
  // other (chosen reference). Indices captured at launch survive user switching.
  private regFlow: 'register' | 'align' = 'register';
  private regSourceIdx = -1; // image the transform will be attached to (moving)
  private regRefIdx = -1; // reference image index (align flow only)

  private async ensureRegWorkerUrl(): Promise<string> {
    const cached = this.host.getCachedRegWorkerUrl();
    if (cached) return cached;
    const resp = await fetch(this.host.getRegWorkerUrl()!);
    if (!resp.ok) throw new Error(`Reg worker fetch failed: ${resp.status}`);
    const src = await resp.text();
    const url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
    this.host.setCachedRegWorkerUrl(url);
    return url;
  }

  private setRegButtonsEnabled(enabled: boolean): void {
    for (const id of ['btn-reg-mni', 'btn-reg-custom', 'btn-align'] as const) {
      const b = document.getElementById(id) as HTMLButtonElement | null;
      if (b) b.disabled = !enabled;
    }
  }

  /** kind 'idle' resets the box to neutral text; 'busy' shows the progress track. */
  private showRegStatus(kind: 'busy' | 'ok' | 'fail' | 'idle', text: string, pct?: number): void {
    const box = document.getElementById('reg-status');
    const txt = document.getElementById('reg-status-text');
    const fill = document.getElementById('reg-fill');
    if (!box || !txt || !fill) return;
    box.classList.remove('reg-hidden', 'busy', 'ok', 'fail');
    txt.textContent = text;
    if (kind === 'busy') {
      box.classList.add('busy');
      fill.style.width = `${Math.max(0, Math.min(100, Math.round((pct ?? 0) * 100)))}%`;
    } else if (kind !== 'idle') {
      box.classList.add(kind);
      fill.style.width = kind === 'ok' ? '100%' : '0%';
    }
    this.setRegButtonsEnabled(kind !== 'busy');
    const cancelBtn = document.getElementById('btn-reg-cancel') as HTMLButtonElement | null;
    if (cancelBtn) cancelBtn.style.display = kind === 'busy' ? 'inline-block' : 'none';
  }

  private terminateRegWorker(): void {
    this.generation++;
    this.regSource = null;
    this.pendingTemplate = null;
    if (this.regWorker) {
      this.regWorker.terminate();
      this.regWorker = null;
    }
    this.regBusy = false;
  }

  isBusy(): boolean {
    return this.regBusy;
  }

  handleTemplateData(m: RegLaunchOptions): void {
    if (
      !this.regBusy ||
      this.pendingTemplate !== m.mode ||
      (m.requestId !== undefined && m.requestId !== this.generation)
    )
      return;
    this.pendingTemplate = null;
    void this.launchRegWorker(m);
  }

  async startRegistration(mode: 'mni' | 'custom'): Promise<void> {
    if (this.regBusy) return;
    const generation = this.generation;
    this.regBusy = true;
    this.regFlow = 'register';
    this.regSourceIdx = this.host.getActiveIndex();
    this.regSource = this.host.getImages()[this.regSourceIdx];
    this.regTime = this.host.getTimeIndex?.() ?? 0;
    this.regRefIdx = -1;
    this.showRegStatus('busy', 'Loading the full volume…', 0);
    try {
      const ok = await this.host.ensureFullVolume();
      if (generation !== this.generation) return;
      if (!ok) {
        this.terminateRegWorker();
        this.showRegStatus('fail', 'Could not load the full volume — registration needs all voxels.');
        return;
      }
      if (
        !this.regSource ||
        this.host.getImages()[this.regSourceIdx] !== this.regSource ||
        this.host.getActiveIndex() !== this.regSourceIdx
      ) {
        throw new Error('Source image changed while loading');
      }
      if (!this.host.getHeader() || !this.host.getVolumeData() || !this.host.isFullVolumeLoaded()) {
        this.terminateRegWorker();
        this.showRegStatus('fail', 'Load the full volume first — registration needs all voxels.');
        return;
      }
      this.pendingTemplate = mode;
      this.showRegStatus('busy', mode === 'mni' ? 'Resolving MNI template…' : 'Pick a template volume…', 0);
      this.host.postMessage({ type: 'getTemplate', mode, requestId: generation });
    } catch (err) {
      if (generation === this.generation) this.handleHostFailure(errorMessage(err), false);
    }
  }

  async cancel(): Promise<void> {
    if (!this.regBusy) return;
    this.terminateRegWorker();
    this.showRegStatus('idle', 'Registration cancelled.');
  }

  private handleRegProgress(d: RegProgressMessage): void {
    if (!this.regBusy) return;
    this.showRegStatus('busy', d.phase ? `${d.phase}… ${Math.round((d.pct ?? 0) * 100)}%` : 'Registering…', d.pct);
  }

  handleHostFailure(message: string, cancelled: boolean, requestId?: number): void {
    if (requestId !== undefined && (requestId !== this.generation || !this.pendingTemplate)) return;
    this.terminateRegWorker();
    if (cancelled) this.showRegStatus('idle', 'Registration cancelled.');
    else this.showRegStatus('fail', `Registration failed: ${message}`);
    console.error('[NiftiSpy] Registration:', message);
  }

  private async launchRegWorker(m: RegLaunchOptions): Promise<void> {
    const generation = this.generation;
    try {
      this.showRegStatus('busy', `Registering to ${m.name}…`, 0);
      const srcImg = this.host.getImages()[this.regSourceIdx];
      if (!srcImg?.data || srcImg !== this.regSource) throw new Error('Source volume missing or changed');
      const refImg = this.regFlow === 'align' ? this.host.getImages()[this.regRefIdx] : null;
      const imagesChanged = () =>
        this.host.getImages()[this.regSourceIdx] !== srcImg ||
        (refImg && this.host.getImages()[this.regRefIdx] !== refImg);
      const moving = registrationFrame(srcImg, this.regTime);
      const url = await this.ensureRegWorkerUrl();
      if (generation !== this.generation || !this.regBusy) return;
      if (imagesChanged()) throw new Error('Images changed during registration');
      this.regWorker = new Worker(url);

      const w = this.regWorker;
      w.onmessage = (ev: MessageEvent) => {
        if (w !== this.regWorker || !this.regBusy) return;
        if (imagesChanged()) {
          this.handleHostFailure('Images changed during registration', false);
          return;
        }
        const d = ev.data;
        if (d?.type === 'regProgress') this.handleRegProgress(d);
        else if (d?.type === 'regResult') this.finishRegistration(d);
        else if (d?.type === 'regError') this.handleHostFailure(d.message || 'Registration failed', false);
      };
      w.onerror = () => {
        if (w === this.regWorker) this.handleHostFailure('Registration worker crashed', false);
      };

      const msg: RegInitMessage = {
        type: 'initReg',
        mode: m.mode,
        tplName: m.name,
        moving: {
          ...moving,
          datatype: 16,
          littleEndian: true,
          slope: 1,
          inter: 0,
        },
        template: typeof m.bytes === 'number' ? new Uint8Array(m.bytes) : new Uint8Array(m.bytes ?? new ArrayBuffer(0)),
      };
      // Compare-mode Align flow: the reference is another loaded image, shipped
      // as a pre-decoded volume instead of NIfTI bytes.
      if (this.regFlow === 'align') {
        if (!refImg?.data) throw new Error('Reference volume missing');
        msg.templateVolume = registrationFrame(refImg, this.regTime);
        this.showRegStatus('busy', `Aligning ${srcImg.name} → ${refImg.name}…`, 0);
      }
      const transfers: Transferable[] = [moving.data];
      if (msg.templateVolume) transfers.push(msg.templateVolume.data);
      if (msg.template?.byteLength) transfers.push(msg.template.buffer);
      w.postMessage(msg, transfers);
    } catch (err) {
      if (generation === this.generation) this.handleHostFailure(errorMessage(err), false);
    }
  }

  /**
   * Compare-mode Align: register `refIdx`'s counterpart (the other compared
   * image) onto `refIdx` as reference. Stores only the transform on the moving
   * image — both volumes keep their native data untouched.
   */
  async startAlign(refIdx: number): Promise<void> {
    if (this.regBusy) {
      this.host.showToast('A registration is already running.');
      return;
    }
    const img0 = this.host.getComparedImage(0);
    const img1 = this.host.getComparedImage(1);
    if (!img0 || !img1) {
      this.host.showToast('Enter compare mode with two images first.');
      return;
    }
    const pair = this.host.getCompareIndices();
    const ref = this.host.getImages()[refIdx];
    const movIdx = refIdx === pair.a ? pair.b : pair.a;
    const mov = this.host.getImages()[movIdx];
    if (!ref || !mov || ref === mov || (refIdx !== pair.a && refIdx !== pair.b)) {
      this.host.showToast('Pick one of the two compared images as reference.');
      return;
    }
    const generation = this.generation;
    this.regBusy = true;
    this.regFlow = 'align';
    this.regSourceIdx = movIdx;
    this.regRefIdx = refIdx;
    this.regSource = mov;
    this.regTime = this.host.getTimeIndex?.() ?? 0;
    this.showRegStatus('busy', 'Loading both images…', 0);
    try {
      await this.host.ensureImage(pair.a, 'active', 'user');
      if (generation !== this.generation) return;
      await this.host.ensureImage(pair.b, 'active', 'user');
      if (generation !== this.generation) return;
      if (this.host.getImages()[refIdx] !== ref || this.host.getImages()[movIdx] !== mov) {
        throw new Error('Images changed while loading');
      }
    } catch {
      if (generation !== this.generation) return;
      this.terminateRegWorker();
      this.showRegStatus('fail', 'Both images must be fully loaded before aligning.');
      return;
    }
    this.showRegStatus('busy', `Aligning ${mov.name} → ${ref.name}…`, 0);
    // Reuse the custom-template pipeline; launchRegWorker attaches the
    // reference volume payload for the align flow.
    void this.launchRegWorker({ mode: 'custom', name: ref.name });
  }

  private finishRegistration(d: RegResultMessage): void {
    try {
      this.terminateRegWorker();
      const srcImg = this.host.getImages()[this.regSourceIdx];
      if (!srcImg?.header) throw new Error('Source image missing');
      const m = d.alignM;
      if (
        !Array.isArray(m) ||
        m.length !== 16 ||
        !m.every(Number.isFinite) ||
        !validAffine([m.slice(0, 4), m.slice(4, 8), m.slice(8, 12)]) ||
        m[12] !== 0 ||
        m[13] !== 0 ||
        m[14] !== 0 ||
        m[15] !== 1
      ) {
        throw new Error('Invalid registration transform');
      }
      if (d.cost !== undefined && (!Number.isFinite(d.cost) || d.cost >= 5)) {
        throw new Error('Insufficient overlap for registration');
      }
      if (
        this.regFlow === 'register' &&
        (!validAffine([d.srow_x, d.srow_y, d.srow_z]) ||
          ![d.nx, d.ny, d.nz].every((n) => Number.isSafeInteger(n) && n > 0) ||
          d.tplData?.byteLength !== d.nx * d.ny * d.nz * 4)
      ) {
        throw new Error('Invalid template grid');
      }

      // ITK-SNAP style: attach the transform, keep the original volume data
      // and header completely untouched.
      const saveTransform = (ref: VolumeImage, name: string) => {
        srcImg.align = { m: m.slice(), ref: name };
        references.set(srcImg.align, new WeakSet([ref]));
        this.host.clearCompareCaches();
      };

      const secs = ((d.durationMs || 0) / 1000).toFixed(1);
      const cm = typeof d.cost === 'number' ? ` · cost ${d.cost.toFixed(3)} (${d.costMode})` : '';

      if (this.regFlow === 'align') {
        // Enter/refresh overlay compare: reference is the base (img0), moving
        // image (with the new transform) is the overlay (img1).
        const refIdx = this.regRefIdx;
        const movIdx = this.regSourceIdx;
        const ref = this.host.getImages()[refIdx];
        saveTransform(ref, ref.name);
        this.host.setCompareIndices(refIdx, movIdx);
        this.host.enterCompareOverlayUI();
        this.showRegStatus('ok', `Aligned in ${secs}s${cm} · transform stored, original data untouched`);
      } else {
        // Template-space registration: add the template volume next to the
        // source image, then show the aligned overlay (template as base).
        const hdrTpl: NiiHeader = {
          ...srcImg.header,
          voxOffset: 0,
          littleEndian: true,
          dt: 0,
          xyzt_units: 2,
          descrip: d.tplName,
          qform_code: 0,
          qfac: 1,
          sform_code: 2,
          sform: undefined,
          quatern_b: 0,
          quatern_c: 0,
          quatern_d: 0,
          qoffset_x: 0,
          qoffset_y: 0,
          qoffset_z: 0,
          pixDims: [d.dx, d.dy, d.dz],
        };
        hdrTpl.ndim = 3;
        hdrTpl.nt = 1;
        hdrTpl.nu = 1;
        hdrTpl.nx = d.nx;
        hdrTpl.ny = d.ny;
        hdrTpl.nz = d.nz;
        hdrTpl.dx = d.dx;
        hdrTpl.dy = d.dy;
        hdrTpl.dz = d.dz;
        hdrTpl.datatype = 16;
        hdrTpl.bitpix = 32;
        hdrTpl.bytesPerVoxel = 4;
        hdrTpl.scl_slope = 1;
        hdrTpl.scl_inter = 0;
        hdrTpl.isGzip = false;
        hdrTpl.totalVoxels3D = d.nx * d.ny * d.nz;
        hdrTpl.sliceSizeXY = d.nx * d.ny;
        hdrTpl.volumeBytes = d.nx * d.ny * d.nz * 4;
        hdrTpl.srow_x = [...d.srow_x];
        hdrTpl.srow_y = [...d.srow_y];
        hdrTpl.srow_z = [...d.srow_z];
        hdrTpl.orientation = d.orientation ?? detectOrientation(d.srow_x, d.srow_y, d.srow_z);

        const tplTag = String(d.tplName).replace(/\.nii(\.gz)?$/i, '');
        // Only reuse a previous template if its grid and voxel values match.
        // A source or another volume with the same basename is not a template.
        const data = new Float32Array(d.tplData);
        let tplIdx = this.host.getImages().findIndex((im) => {
          if (im === srcImg || !templates.has(im) || im.name !== tplTag || !im.header || !im.data) return false;
          const h = im.header;
          if (h.nx !== d.nx || h.ny !== d.ny || h.nz !== d.nz || im.data.length !== data.length) return false;
          for (const row of ['srow_x', 'srow_y', 'srow_z'] as const) {
            if (!h[row].every((x, i) => x === d[row][i])) return false;
          }
          for (let i = 0; i < data.length; i++) if (data[i] !== im.data[i]) return false;
          return true;
        });
        if (tplIdx < 0) {
          this.host.getImages().push({
            header: hdrTpl,
            data,
            min: d.tplMin,
            max: d.tplMax,
            name: tplTag,
            url: '',
            directUrl: '',
            slope: 1,
            inter: 0,
            colormap: srcImg.colormap,
            state: 'ready',
            lastAccess: Date.now(),
          });
          tplIdx = this.host.getImages().length - 1;
          templates.add(this.host.getImages()[tplIdx]);
        }
        saveTransform(this.host.getImages()[tplIdx], String(d.tplName));
        const srcIdx = this.host.getImages().indexOf(srcImg);
        this.host.getImages()[srcIdx].selected = true;
        this.host.getImages()[tplIdx].selected = true;
        this.host.setCompareIndices(tplIdx, srcIdx);
        this.host.enterCompareOverlayUI();
        this.showRegStatus('ok', `Aligned to ${tplTag} in ${secs}s${cm} · original preserved, overlay shown`);
      }
    } catch (err) {
      this.handleHostFailure(errorMessage(err), false);
    }
  }
}
