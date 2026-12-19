const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');

const runtime = { exports: {} };
const code = esbuild.buildSync({
  stdin: {
    contents: `
    export * from './src/nifti/headerParser';
    export * from './src/nifti/sliceExtractor';
    export * from './webview/viewer/orientation';
    export * from './webview/viewer/geometry';
  `,
    loader: 'ts',
    resolveDir: path.join(__dirname, '..'),
  },
  write: false,
  platform: 'node',
  format: 'cjs',
  bundle: true,
});
new Function('module', 'exports', 'require', code.outputFiles[0].text)(runtime, runtime.exports, require);
const {
  parseNiiHeaderBytes: parse,
  parseNiiHeaderQuick: quick,
  parseNiiHeader: parseStrict,
  detectOrientation,
  computeFlipsForHeader,
  extractSingleSlice,
  extractAxialSliceFromRange,
  voxelToWorld,
  worldToVoxel,
  voxelRectangleArea,
} = runtime.exports;

function fixture(v2, le, paired = false) {
  const size = v2 ? 540 : 348;
  const bytes = new Uint8Array(size + 4 + 4 * 5 * 6 * 2 * 2);
  const view = new DataView(bytes.buffer);
  const putInt = (offset, value) =>
    v2 ? view.setBigInt64(offset, BigInt(value), le) : view.setInt16(offset, value, le);
  const putReal = (offset, value) => (v2 ? view.setFloat64(offset, value, le) : view.setFloat32(offset, value, le));
  const step = v2 ? 8 : 4;
  view.setInt32(0, size, le);
  bytes.set(Buffer.from((paired ? 'ni' : 'n+') + (v2 ? '2\0\r\n\x1a\n' : '1\0')), v2 ? 4 : 344);
  [4, 4, 5, 6, 2].forEach((v, i) => putInt((v2 ? 16 : 40) + (v2 ? 8 : 2) * i, v));
  [-1, 2, 3, 4, 1.375].forEach((v, i) => putReal((v2 ? 104 : 76) + step * i, v));
  view.setInt16(v2 ? 12 : 70, 4, le);
  view.setInt16(v2 ? 14 : 72, 16, le);
  if (v2) view.setBigInt64(168, paired ? 16n : 544n, le);
  else view.setFloat32(108, paired ? 16 : 352, le);
  putReal(v2 ? 176 : 112, -2);
  putReal(v2 ? 184 : 116, 12);
  if (v2) view.setInt32(500, 10, le);
  else view.setUint8(123, 10);
  bytes.set(Buffer.from('geometry'), v2 ? 240 : 148);
  if (v2) view.setInt32(344, 1, le);
  else view.setInt16(252, 1, le);
  [0, 0, Math.SQRT1_2, 11, 13, 17].forEach((v, i) => putReal((v2 ? 352 : 256) + step * i, v));
  for (let i = 0; i < 240; i++) view.setInt16(size + 4 + 2 * i, i, le);
  return bytes;
}

function near(a, b) {
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < 1e-5, a + ' != ' + b);
}

for (const v2 of [false, true])
  for (const le of [false, true]) {
    test('NIfTI-' + (v2 ? 2 : 1) + (le ? ' LE' : ' BE') + ' layout, qfac, scaling, timepoints, paired offset', () => {
      const bytes = fixture(v2, le);
      const h = quick(bytes);
      assert.deepEqual(parseStrict(bytes.buffer, false), h);
      assert.deepEqual([h.nx, h.ny, h.nz, h.nt, h.volumeBytes], [4, 5, 6, 2, 480]);
      assert.deepEqual([h.dx, h.dy, h.dz, h.dt, h.qfac, h.xyzt_units], [2, 3, 4, 1.375, -1, 10]);
      assert.equal(h.descrip, 'geometry');
      assert.equal(h.orientation, 'ALI');
      near(voxelToWorld(h, 1, 2, 3), [5, 15, 5]);
      near(worldToVoxel(h, 5, 15, 5), [1, 2, 3]);
      assert.deepEqual([...extractSingleSlice(bytes, h, 'sagittal', 1, 1).slice(0, 3)], [-230, -238, -246]);
      assert.equal(quick(fixture(v2, le, true), { separateImg: true }).voxOffset, 16);
      assert.equal(quick(fixture(v2, le, true)), null);
      const view = new DataView(bytes.buffer);
      if (v2) view.setInt32(348, 4, le);
      else view.setInt16(254, 4, le);
      const values = [2, 0, 0, 11, 0, 3, 0, 13, 0, 0, -4, 17];
      values.forEach((v, i) => (v2 ? view.setFloat64(400 + 8 * i, v, le) : view.setFloat32(280 + 4 * i, v, le)));
      const s = quick(bytes);
      assert.equal(s.sform_code, 4);
      assert.equal(s.orientation, 'RAI');
      near(voxelToWorld(s, 1, 2, 3), [13, 19, 5]);
      assert.deepEqual(computeFlipsForHeader(s).coronal, { flipX: true, flipY: true });
    });
  }

test('every signed axis permutation is inferred from columns, not rows', () => {
  for (const order of [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ])
    for (let mask = 0; mask < 8; mask++) {
      const rows = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
      let expected = '';
      order.forEach((axis, i) => {
        const negative = mask & (1 << i);
        rows[axis][i] = (negative ? -1 : 1) * (i + 1);
        expected += (negative ? 'LPI' : 'RAS')[axis];
      });
      assert.equal(detectOrientation(...rows), expected);
    }
});

test('rotate or shear an ROI and convert source units to mm before computing its area', () => {
  const h = {
    ...quick(fixture(false, true)),
    sform_code: 1,
    xyzt_units: 3,
    srow_x: [1000 * Math.SQRT1_2, -1000 * Math.SQRT1_2, 0, 0],
    srow_y: [1000 * Math.SQRT1_2, 1000 * Math.SQRT1_2, 0, 0],
    srow_z: [0, 0, 1000, 0],
  };
  near([voxelRectangleArea(h, [0, 0, 0], [10, 0, 0], [0, 10, 0])], [100]);
  const shear = {
    ...h,
    xyzt_units: 1,
    srow_x: [0.001, 0.0005, 0, 0],
    srow_y: [0, 0.002, 0, 0],
    srow_z: [0, 0, 0.003, 0],
  };
  near([voxelRectangleArea(shear, [0, 0, 0], [10, 0, 0], [0, 10, 0])], [200]);
  near(worldToVoxel(shear, ...voxelToWorld(shear, 3, 4, 1)), [3, 4, 1]);
});

test('Analyze does not interpret its unrelated fields as qform or sform', () => {
  const bytes = fixture(false, true, true);
  bytes.fill(0, 344, 348);
  const h = quick(bytes, { separateImg: true });
  assert.equal(h.orientation, 'unknown');
  assert.equal(h.qform_code, 0);
  assert.equal(h.voxOffset, 16);
});

test('zero slope disables intercept, and bad headers and truncated slices fail explicitly', () => {
  const bytes = fixture(false, true);
  const view = new DataView(bytes.buffer);
  view.setFloat32(112, 0, true);
  const h = quick(bytes);
  assert.deepEqual([...extractSingleSlice(bytes, h, 'axial', 0).slice(0, 3)], [0, 1, 2]);
  assert.equal(extractSingleSlice(bytes.slice(0, -1), h, 'axial', 0, 1), null);
  assert.throws(() => extractAxialSliceFromRange(bytes.slice(0, 3), h), /Truncated/);
  for (const [field, value] of [
    [40, 8],
    [42, -1],
    [70, 1024],
    [70, 128],
    [72, 8],
    [344, 0],
  ]) {
    const invalid = bytes.slice();
    new DataView(invalid.buffer).setInt16(field, value, true);
    assert.equal(quick(invalid), null);
    assert.throws(() => parse(invalid, { strict: true }), /NIfTI/);
  }
  const n2 = fixture(true, false);
  assert.equal(quick(n2.slice(0, 348)), null);
  assert.throws(() => parseStrict(n2.slice(0, 539).buffer, false), /too small/);
  new DataView(n2.buffer).setBigInt64(24, 2n ** 53n, false);
  assert.equal(quick(n2), null);
});
