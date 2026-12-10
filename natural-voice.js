// Kokoro JS and ONNX weights: https://github.com/hexgrad/kokoro
// Browser-only English neural speech; no user text is sent to a TTS server.
let modelPromise=null, modelReady=false;
async function getModel(){
 if(!modelPromise){modelPromise=(async()=>{const {KokoroTTS}=await import("https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js");const model=await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX",{dtype:"q8",device:"wasm",progress_callback:p=>{if(!modelReady)self.postMessage({type:"progress",status:p.status,progress:p.progress,file:p.file})}});modelReady=true;self.postMessage({type:"ready"});return model;})().catch(e=>{modelPromise=null;throw e});}
 return modelPromise;
}
let queue=Promise.resolve();
self.onmessage=e=>{const {id,text,voice}=e.data;queue=queue.catch(()=>{}).then(async()=>{try{const model=await getModel();self.postMessage({type:"generating",id});const audio=await model.generate(text,{voice});const wav=typeof audio.toBlob==="function"?audio.toBlob():new Blob([audio.toWav()],{type:"audio/wav"});self.postMessage({type:"audio",id,wav});}catch(err){self.postMessage({type:"error",id,message:String(err?.message||err)});}});};
