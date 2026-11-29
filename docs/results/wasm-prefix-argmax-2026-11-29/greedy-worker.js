onmessage = async ({data: prompt}) => {
  try {
    const {fusedFmaAvailable, relaxedDotAvailable} = await import('./capabilities.js');
    if (!crossOriginIsolated || !relaxedDotAvailable() || !fusedFmaAvailable())
      throw Error('This benchmark requires threads, relaxed dot and fused FMA');
    importScripts('./greedy.js');
    const module = await createTextModule({mainScriptUrlOrBlob: new URL('./greedy.js', location.href).href});
    const blobs = [];
    for (const name of ['config.json', 'model.q35h']) {
      const response = await fetch('./' + name);
      if (!response.ok) throw Error('Could not fetch ' + name);
      blobs.push({name, data: await response.blob()});
    }
    module.FS.mkdir('/model');
    module.FS.mount(module.WORKERFS, {blobs}, '/model');
    const {bufferWorkerFSReads} = await import('./workerfs.js');
    const restore = bufferWorkerFSReads(module.WORKERFS);
    const call = (name, args) => {
      const result = JSON.parse(module.ccall(name, 'string', args.map(() => 'string'), args));
      if (result.error) throw Error(result.error);
      return result;
    };
    const model = call('load_text_model', []);
    restore();
    module.FS.unmount('/model');
    blobs.length = 0;
    const warmup = call('generate', [JSON.stringify(prompt)]);
    const measured = call('generate', [JSON.stringify(prompt)]);
    postMessage({model, warmup, measured});
  } catch (error) { postMessage({error: String(error.stack || error)}); }
};
