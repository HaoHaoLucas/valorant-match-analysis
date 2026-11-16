import type { EventRegion } from '../api';

export type Point = [number, number];
export type CustomRegionSet = { version: 1; mode: 'system' | 'custom'; regions: EventRegion[] };
export const emptyRegionSet = (): CustomRegionSet => ({version:1,mode:'system',regions:[]});
export const regionStorageKey = (map: string) => `fieldwork.regions.v1.${map.toLowerCase()}`;

export function rectangle(a: Point, b: Point): Point[] {
  const [left,right]=[a[0],b[0]].sort((x,y)=>x-y), [top,bottom]=[a[1],b[1]].sort((x,y)=>x-y);
  return [[left,top],[right,top],[right,bottom],[left,bottom]];
}

const EPS=1e-8;
const cross=(a:Point,b:Point,c:Point)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
function onSegment(p:Point,a:Point,b:Point) {
  return Math.abs(cross(a,b,p))<EPS && p[0]>=Math.min(a[0],b[0])-EPS && p[0]<=Math.max(a[0],b[0])+EPS && p[1]>=Math.min(a[1],b[1])-EPS && p[1]<=Math.max(a[1],b[1])+EPS;
}
function intersects(a:Point,b:Point,c:Point,d:Point) {
  return onSegment(a,c,d)||onSegment(b,c,d)||onSegment(c,a,b)||onSegment(d,a,b)||
    (cross(a,b,c)*cross(a,b,d)<0 && cross(c,d,a)*cross(c,d,b)<0);
}
export function validPolygon(p: unknown): p is Point[] {
  if (!Array.isArray(p) || p.length<3 || p.length>64 || !p.every(v=>Array.isArray(v) && v.length===2 && v.every(n=>typeof n==='number' && Number.isFinite(n) && n>=0 && n<=100))) return false;
  const points=p as Point[],n=points.length;
  const xs=points.map(v=>v[0]),ys=points.map(v=>v[1]);
  if(Math.max(...xs)-Math.min(...xs)<1 || Math.max(...ys)-Math.min(...ys)<1) return false;
  let area=0;
  for(let i=0;i<n;i++) {
    const a=points[i],b=points[(i+1)%n],c=points[(i+2)%n];
    if(Math.hypot(a[0]-b[0],a[1]-b[1])<EPS) return false;
    // Adjacent edges may continue straight, but may not fold back over each other.
    if(Math.abs(cross(a,b,c))<EPS && (a[0]-b[0])*(c[0]-b[0])+(a[1]-b[1])*(c[1]-b[1])>EPS) return false;
    area+=a[0]*b[1]-b[0]*a[1];
    for(let j=i+1;j<n;j++) {
      if(j===i+1 || (i===0 && j===n-1)) continue;
      if(intersects(a,b,points[j],points[(j+1)%n])) return false;
    }
  }
  return Math.abs(area)/2>=1;
}
export function isRectangle(p:Point[]) {
  if(p.length!==4)return false;
  const [a,b,c,d]=p;
  return a[0]===d[0] && b[0]===c[0] && a[1]===b[1] && c[1]===d[1] && b[0]>a[0] && c[1]>b[1];
}

export function parseRegionSet(raw: string | null): CustomRegionSet {
  if (!raw) return emptyRegionSet();
  const value=JSON.parse(raw);
  if (value?.version!==1 || !['system','custom'].includes(value.mode) || !Array.isArray(value.regions) || value.regions.length>64) throw Error('无法读取已保存区域，数据格式不正确。');
  const ids=new Set<string>(),names=new Set<string>();
  for (const r of value.regions) {
    if (typeof r.id!=='string' || !r.id.startsWith('custom-') || ids.has(r.id) || typeof r.name!=='string' || !r.name.trim() || r.name.length>40 || names.has(r.name.trim().toLowerCase()) || !validPolygon(r.polygon)) throw Error('已保存区域中有重复名称或无效边界。');
    ids.add(r.id);names.add(r.name.trim().toLowerCase());
  }
  return {version:1,mode:value.mode,regions:value.regions.map((r:EventRegion)=>({...r,group:'自定义',original_name:r.name}))};
}

export function nameError(name: string, regions: EventRegion[], id?: string) {
  if (!name.trim()) return '请输入区域名称。';
  if (name.trim().length>40) return '区域名称最多 40 个字。';
  if (regions.some(r=>r.id!==id && r.name.trim().toLowerCase()===name.trim().toLowerCase())) return '这张地图已经有同名区域，请换一个名称。';
  return '';
}

export function containsPoint(point: Point, polygon: Point[]) {
  // Ray casting supports concave regions; shared boundaries remain ambiguous.
  let inside=false;
  for(let i=0,j=polygon.length-1;i<polygon.length;j=i++) {
    const a=polygon[j],b=polygon[i];
    if(onSegment(point,a,b))return true;
    if((a[1]>point[1])!==(b[1]>point[1]) && point[0]<(b[0]-a[0])*(point[1]-a[1])/(b[1]-a[1])+a[0]) inside=!inside;
  }
  return inside;
}

export function customRegionAt(point: Point | null, regions: EventRegion[]) {
  if (!point || !point.every(Number.isFinite) || point.some(v=>v<0 || v>100)) return 'unknown';
  const matches=regions.filter(r=>containsPoint(point,r.polygon));
  return matches.length===1?matches[0].id:'unknown';
}
