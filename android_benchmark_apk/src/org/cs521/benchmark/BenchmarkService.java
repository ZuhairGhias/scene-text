package org.cs521.benchmark;
import android.app.*;
import android.content.*;
import android.os.*;
import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.*;
/** Runs native code in :benchmark; Messenger messages carry only small status updates. */
public class BenchmarkService extends Service {
  public static final int START=1,CANCEL=2,PROGRESS=3,DONE=4;
  private final AtomicBoolean active=new AtomicBoolean(false),cancelled=new AtomicBoolean(false);
  private final Handler main=new Handler(Looper.getMainLooper());
  private Messenger client;private volatile File runDir;private volatile long lastHeartbeat;
  private final Runnable watchdog=new Runnable(){public void run(){if(active.get()&&SystemClock.elapsedRealtime()-lastHeartbeat>120000){android.os.Process.killProcess(android.os.Process.myPid());}else if(active.get())main.postDelayed(this,1000);}};
  private final Messenger endpoint=new Messenger(new Handler(Looper.getMainLooper()){
    public void handleMessage(Message m){
      if(m.what==START&&active.compareAndSet(false,true)){
        cancelled.set(false);client=m.replyTo;Bundle b=m.getData();
        runDir=new File(b.getString("run"));lastHeartbeat=SystemClock.elapsedRealtime();main.postDelayed(watchdog,1000);
        new Thread(()->runBenchmark(b),"IREE benchmark").start();
      }else if(m.what==CANCEL&&active.get()){
        cancelled.set(true);main.postDelayed(()->{if(active.get()&&cancelled.get())android.os.Process.killProcess(android.os.Process.myPid());},3000);
      }
    }
  });
  @Override public IBinder onBind(Intent i){return endpoint.getBinder();}
  private void tell(int what,String text){lastHeartbeat=SystemClock.elapsedRealtime();try{Message m=Message.obtain(null,what);Bundle b=new Bundle();b.putString("text",text);m.setData(b);if(client!=null)client.send(m);}catch(RemoteException ignored){}}
  private int thermal(){try{return ((PowerManager)getSystemService(POWER_SERVICE)).getCurrentThermalStatus();}catch(Exception e){return -1;}}
  private void checkpoint()throws InterruptedException{if(cancelled.get())throw new InterruptedException("Cancelled or app left foreground");}
  private void runBenchmark(Bundle b){
    try{
      if(!b.containsKey("fixtures")){runCase(b,null,runDir);return;}
      File batchDir=runDir;JSONObject batch=new JSONObject().put("status","RUNNING").put("started_utc",Instant.now().toString());JSONArray results=new JSONArray();batch.put("cases",results);
      try{
        JSONArray selection=new JSONArray(b.getString("fixtures"));if(selection.length()<1||selection.length()>64)throw new IOException("Select 1 to 64 cases");
        batch.put("selected_cases",selection.length());Reports.save(batchDir,batch);
        ModelBundle model=ModelBundle.load(new File(b.getString("model")),Build.SUPPORTED_ABIS[0]);
        // Resolve every selection before running any case.
        List<FixturePack.Case> resolved=new ArrayList<>();Set<String> seen=new HashSet<>();Map<String,FixturePack> packs=new HashMap<>();
        for(int i=0;i<selection.length();i++){
          checkpoint();tell(PROGRESS,"Validating selected test "+(i+1)+" / "+selection.length());
          JSONObject item=selection.getJSONObject(i);String path=item.getString("directory");FixturePack pack=packs.get(path);if(pack==null){pack=FixturePack.load(new File(path));packs.put(path,pack);}FixturePack.Case found=null;
          for(FixturePack.Case c:pack.cases)if(c.id.equals(item.getString("id")))found=c;
          if(found==null||!found.compatible(model.manifest.getString("fixture_id")))throw new IOException("Selected fixture is incompatible with model");
          if(!seen.add(pack.id+"/"+found.id))throw new IOException("Duplicate selected fixture");resolved.add(found);
        }
        for(int i=0;i<resolved.size();i++){
          checkpoint();JSONObject r=runCase(b,resolved.get(i),new File(batchDir,"cases/"+(i+1)));results.put(r);Reports.save(batchDir,batch);
          if(!"COMPLETE".equals(r.optString("status"))){batch.put("status",r.optString("status","FAILED"));break;}
        }
        if("RUNNING".equals(batch.getString("status")))batch.put("status","COMPLETE");
      }catch(InterruptedException e){batch.put("status","CANCELLED").put("error",e.getMessage());}
      catch(Exception e){batch.put("status","FAILED").put("error",e.toString());}
      batch.put("finished_utc",Instant.now().toString());Reports.save(batchDir,batch);
    }catch(Exception e){tell(PROGRESS,"Report write failed: "+e.getMessage());}
    finally{active.set(false);main.removeCallbacks(watchdog);tell(DONE,"Finished");}
  }
  private JSONObject runCase(Bundle b,FixturePack.Case fixture,File caseDir){
    JSONObject r=new JSONObject();JSONArray samples=new JSONArray();long handle=0;
    try{
      ModelBundle model=ModelBundle.load(new File(b.getString("model")),Build.SUPPORTED_ABIS[0]);String id=model.manifest.getString("fixture_id");
      r.put("schema_version",1).put("app_version","0.3.0").put("status","RUNNING").put("execution","NOT EVALUATED").put("agreement","NOT EVALUATED");
      r.put("model_name",model.manifest.getString("name")).put("variant",model.manifest.getString("variant")).put("model_sha256",model.manifest.getString("model_sha256")).put("model_manifest",model.manifest);
      r.put("device",Build.MANUFACTURER+" "+Build.MODEL).put("device_fingerprint",Build.FINGERPRINT).put("android",Build.VERSION.RELEASE+" / API "+Build.VERSION.SDK_INT).put("abi",Build.SUPPORTED_ABIS[0]);
      r.put("runtime_revision",Fixtures.REVISION).put("fixture_id",id).put("input_shape",model.manifest.getJSONArray("input_shape")).put("workers",2).put("backend","local-task").put("preset","cpu-2w-10warmup-50measure-v1");
      r.put("started_utc",Instant.now().toString()).put("thermal_start",thermal()).put("warmups_completed",0).put("measurements_completed",0).put("samples_ms",samples);
      float[][] inputs=fixture==null?Fixtures.inputs(this,id):fixture.inputs();
      float[] reference=fixture==null?Fixtures.reference(this,id):fixture.reference();
      if(fixture!=null){if(!fixture.compatible(id))throw new IOException("Fixture contract mismatch");r.put("fixture_id",fixture.id).put("fixture_pack_id",fixture.packId).put("fixture_metadata",fixture.metadata);}
      r.put("fixture_contract",id).put("input_sha256",Fixtures.tensorHash(inputs)).put("reference_sha256",Fixtures.tensorHash(new float[][]{reference}));
      Reports.save(caseDir,r);checkpoint();tell(PROGRESS,"Loading model and preparing fixture…");
      handle=NativeEngine.open(model.model.getAbsolutePath(),model.manifest.getString("entry_point"),inputs,Fixtures.inputShape(id));
      checkpoint();tell(PROGRESS,"Checking output correctness…");NativeEngine.invoke(handle);
      float[] out=NativeEngine.readOutput(handle,Fixtures.outputShape(id));
      Core.Agreement a=Core.compare(out,reference,Fixtures.ADD.equals(id)?0:1e-4,Fixtures.ADD.equals(id)?0:1e-4);
      r.put("execution",a.finite?"PASS":"FAIL").put("agreement",a.pass?"PASS":"FAIL").put("output_finite",a.finite);
      if(a.finite)r.put("max_absolute_difference",a.maxAbs).put("mean_absolute_difference",a.meanAbs).put("threshold_0_3_pixel_changes",a.flipped);
      if(!a.finite)throw new IllegalStateException("Output contains non-finite values");
      if(!Fixtures.ADD.equals(id)){
        ByteBuffer bytes=ByteBuffer.allocate(out.length*4).order(ByteOrder.LITTLE_ENDIAN);
        for(float value:out)bytes.putFloat(value);
        File map=new File(caseDir,"output.f32");
        try(FileOutputStream stream=new FileOutputStream(map)){stream.write(bytes.array());}
        r.put("output_sha256",Core.sha256(map));
      }
      for(int i=0;i<10;i++){checkpoint();tell(PROGRESS,"Warmup "+(i+1)+" / 10");NativeEngine.invoke(handle);r.put("warmups_completed",i+1);}
      for(int i=0;i<50;i++){checkpoint();tell(PROGRESS,"Measuring "+(i+1)+" / 50");samples.put(NativeEngine.invoke(handle));r.put("measurements_completed",i+1);}
      checkpoint();double[] values=new double[50];for(int i=0;i<50;i++)values[i]=samples.getDouble(i);
      double[] sorted=values.clone();Arrays.sort(sorted);
      r.put("median_ms",Core.median(values)).put("p95_ms",Core.percentile95(values)).put("min_ms",sorted[0]).put("max_ms",sorted[49]).put("status","COMPLETE");
    }catch(InterruptedException e){try{r.put("status","CANCELLED").put("error",e.getMessage());}catch(JSONException ignored){}}
    catch(Throwable e){try{r.put("status","FAILED").put("execution","FAIL").put("error",e.toString());}catch(JSONException ignored){}}
    finally{
      if(handle!=0)NativeEngine.close(handle);
      try{r.put("samples_ms",samples).put("thermal_end",thermal()).put("finished_utc",Instant.now().toString());Reports.save(caseDir,r);}catch(Exception e){tell(PROGRESS,"Report write failed: "+e.getMessage());}

    }
    return r;
  }
}
