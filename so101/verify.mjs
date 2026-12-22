import {clientVersion,cameraPlacementSchema,observationRequestSchema,observationFrameSchema} from 'hebbian-rua';
import {readFileSync as read} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
const root=join(import.meta.dirname,'field');
const runId=read(join(root,'last.txt'),'utf8').trim();
assert.match(runId,/^[0-9TZ.-]+$/);
const cwd=join(root,'sessions',runId);

const request=observationRequestSchema.parse({arms:['follower'],required_cameras:['fixed','wrist']});
const placements={fixed:cameraPlacementSchema.parse({kind:'fixed'}),wrist:cameraPlacementSchema.parse({kind:'wrist',arm:'follower'})};
const state=JSON.parse(read(join(cwd,'local.json'),'utf8'));
const {startMs,endMs,receivedMs,joints,targets}=state;
assert.deepEqual(joints.map(j=>j.ID),[1,2,3,4,5,6]);
assert.ok(joints.every(j=>j.Model===777 && j.Status===0 && Number.isInteger(j.RawPosition)));
assert.ok(joints.every(j=>j.ReadTimeMs>=startMs && j.ReadTimeMs<=endMs));
for(const cam of request.required_cameras){
  const jpg=read(join(cwd,cam+'.jpg'));
  assert.ok(jpg.length>1024&&jpg.readUInt16BE(0)===0xffd8&&jpg.readUInt16BE(jpg.length-2)===0xffd9);
  assert.ok(receivedMs[cam]>=startMs&&receivedMs[cam]<=endMs);
  const frame=observationFrameSchema.parse({jpeg_base64:jpg.toString('base64'),retrieved_between_unix_seconds:[startMs/1000,endMs/1000]});
  assert.ok(Buffer.from(frame.jpeg_base64,'base64').equals(jpg));
}
const times=[...Object.values(receivedMs),...joints.map(j=>j.ReadTimeMs)];
const report={sdk:clientVersion,mode:'offline validation only',request,placements,frameSchemasPassed:2,rawPositions:joints.map(j=>j.RawPosition),hostReceiveSpanMs:Math.max(...times)-Math.min(...times),detectedPixels:targets,calibrated:false,motionEnabled:false,diagnostics:state.check??null};
console.log(runId,JSON.stringify(report));
