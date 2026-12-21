import { test } from 'node:test';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';
import { decodeDepthU16, depthToRgba, unprojectPixel } from '../src/utils/depthColormap.ts';
import { TURBO_LUT } from '../src/utils/turboLut.ts';
import { schemaDefault, validateSchema, resolveSchema } from '../src/utils/schema.ts';
import { nearestLlmIndex, objectRows, promptBlocks, sortedEvents, toolFailure, worldSnapshot } from '../src/utils/inspector.ts';
import type { SyncedEventRecord } from '../src/types/protocol.ts';
const event = (index: number, frame: number, type = 'LLMCallEvent'): SyncedEventRecord => ({event_index:index,video_frame_idx:frame,type,wall_clock_s:index,sim_time_s:frame/20,resolved_image_urls:[],pruned_from_llm_context:false});

test('LLM follows the cursor without leaking future calls on a frozen frame', () => {
  const events = [event(0,0,'StateEnterEvent'),event(1,0),event(2,0,'ToolEvent'),event(3,0),event(4,9)];
  assert.equal(nearestLlmIndex(events,0,0),null);
  assert.equal(nearestLlmIndex(events,0,2),1);
  assert.equal(nearestLlmIndex(events,0,null),3);
  assert.equal(nearestLlmIndex(events,8,null),3);
  assert.equal(nearestLlmIndex(events,9,null),4);
  assert.equal(nearestLlmIndex([],0,null),null);
});
test('event ordering and nested error messages retain source selection indices', () => {
  const events = [event(8,0),event(2,0)];
  assert.deepEqual(sortedEvents(events).map(row=>row.index),[1,0]);
  assert.equal(events[0].event_index,8);
  assert.deepEqual(toolFailure({...events[0],result:{ok:false,error:{code:'CUSTOM_ERR',message:'fixture'}}}),{code:'CUSTOM_ERR',message:'fixture'});
  assert.equal(toolFailure({...events[0],result:{ok:true}}),null);
});
test('multipart prompts split JSON, spatial summary and recovery feedback without turning image URLs into text', () => {
  const blocks = promptBlocks([{type:'text',text:'{"task_plan":[],"excluded_regions":[]}'},{type:'text',text:'[Arm Spatial Summary]\ndelta: 0.1\nRecovery feedback: try again'},{type:'image_url',image_url:{url:'missing'}}]);
  assert.deepEqual(blocks.map(block=>block.kind),['json','spatial','feedback']);
  assert.deepEqual(blocks[0].content,{task_plan:[],excluded_regions:[]});
  assert.equal(promptBlocks('plain user message')[0].content,'plain user message');
});
test('world data accepts nested snapshots, object maps and pose coordinates in metres', () => {
  const world = worldSnapshot({world:{objects:{box:{label:'fixture',pose_world:{xyz:[1,2,3]},size_xyz:[.1,.2,.3],status:'custom'}}}});
  assert.deepEqual(objectRows(world),[{id:'box',label:'fixture',xyz:[1,2,3],size:[.1,.2,.3],status:'custom'}]);
  assert.equal(objectRows({objects:[{object_id:'custom',xyz_world:[0,0,0]}]})[0].id,'custom');
});
test('browser-native deflate decodes little-endian millimetres exactly', async () => {
  const input = Buffer.alloc(8); [0,1,1234,65535].forEach((value,index)=>input.writeUInt16LE(value,index*2));
  const encoded = deflateSync(input).toString('base64');
  assert.deepEqual([...await decodeDepthU16(encoded,2,2)],[0,1,1234,65535]);
  await assert.rejects(decodeDepthU16(encoded,1,1),/超出尺寸/);
  await assert.rejects(decodeDepthU16(encoded,3,2),/长度/);
  await assert.rejects(decodeDepthU16(encoded,0,1),/尺寸/);
  await assert.rejects(decodeDepthU16('bad!',1,1));
});
test('true 256-entry Turbo table and invalid-depth black do not alter metric samples', () => {
  assert.equal(TURBO_LUT.length,768);
  assert.deepEqual([...TURBO_LUT.slice(0,3)],[48,18,59]);
  const depth = new Uint16Array([0,100,2000]), before = depth.slice();
  const rgba = depthToRgba(depth,.1,2);
  assert.deepEqual([...rgba.slice(0,4)],[0,0,0,255]);
  assert.deepEqual([...rgba.slice(4,7)],[...TURBO_LUT.slice(0,3)]);
  assert.deepEqual([...rgba.slice(8,11)],[...TURBO_LUT.slice(765,768)]);
  assert.deepEqual(depth,before);
  assert.throws(()=>depthToRgba(depth,2,1));
});
test('depth projection applies full K skew and camera-to-world homogeneous transform', () => {
  const depth = new Uint16Array(16).fill(1000);
  const packet = {width:4,height:4,K:[[2,1,0],[0,2,0],[0,0,1]],cam_to_world:[[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]};
  const point = unprojectPixel(3,2,depth,packet)!;
  assert.deepEqual(point.cameraXYZ,[1,1,1]);
  assert.deepEqual(point.worldXYZ,[0,3,4]);
  assert.equal(point.depthM,1);
  assert.equal(unprojectPixel(-1,0,depth,packet),null);
  assert.equal(unprojectPixel(4,0,depth,packet),null);
  assert.equal(unprojectPixel(0,0,new Uint16Array(16),packet),null);
  assert.equal(unprojectPixel(0,0,depth,{...packet,K:[[0,0,0],[0,0,0],[0,0,0]]}),null);
});
test('schema forms derive declared defaults without inventing required identifiers', () => {
  const schema={type:'object',properties:{camera:{type:'string'},mode:{enum:['first','second']},offset:{$ref:'#/$defs/offset'}},$defs:{offset:{type:'array',default:[0,0,0]}}};
  assert.deepEqual({...schemaDefault(schema,schema) as object},{mode:'first',offset:[0,0,0]});
  assert.deepEqual(resolveSchema({$ref:'#/$defs/offset'},schema),schema.$defs.offset);
  assert.deepEqual(schemaDefault({anyOf:[{type:'null'},{type:'integer',default:3}]},{}),3);
});
test('schema checks nested required, vectors, enums, extra keys and numeric bounds', () => {
  const schema={type:'object',required:['vector','mode'],additionalProperties:false,properties:{vector:{type:'array',minItems:3,maxItems:3,items:{type:'number',minimum:-1,maximum:1}},mode:{enum:['custom']},enabled:{type:'boolean'}}};
  assert.deepEqual(validateSchema({vector:[0,0,0],mode:'custom'},schema,schema),[]);
  assert.ok(validateSchema({vector:[2],mode:'bad',extra:3},schema,schema).length>=4);
  assert.ok(validateSchema({},schema,schema).some(error=>error.includes('必填')));
  assert.ok(validateSchema({vector:[0,NaN,0],mode:'custom'},schema,schema).some(error=>error.includes('非有限')));
});
test('schema unions, local refs and forbidden values fail closed for mismatched types', () => {
  const root={$defs:{item:{type:'integer'}}};
  assert.deepEqual(validateSchema(3,{$ref:'#/$defs/item'},root),[]);
  assert.ok(validateSchema(3.2,{$ref:'#/$defs/item'},root).length);
  assert.deepEqual(validateSchema(null,{anyOf:[{type:'string'},{type:'null'}]},{}),[]);
  assert.ok(validateSchema(false,{anyOf:[{type:'string'},{type:'null'}]},{}).length);
  assert.ok(validateSchema('x',false,{}).length);
});
