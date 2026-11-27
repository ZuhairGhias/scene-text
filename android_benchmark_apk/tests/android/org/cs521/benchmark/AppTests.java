package org.cs521.benchmark;
import android.app.*;
import android.content.*;
import android.os.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.zip.*;
import org.json.*;
/** Debug-only instrumentation; excluded from the distributable APK. */
public class AppTests extends Instrumentation {
  private Bundle args;
  @Override public void onCreate(Bundle a){super.onCreate(a);args=a;start();}
  private static void check(boolean v,String text){if(!v)throw new AssertionError(text);}
  @Override public void onStart(){Bundle result=new Bundle();try{
    Context c=getTargetContext();FixturePack pack=FixtureTests.run(c);FixtureTests.selection(this,c);
    if(args!=null&&args.containsKey("fixturepack"))try(InputStream in=new FileInputStream(new File(c.getFilesDir(),args.getString("fixturepack")))){pack=FixturePack.importZip(in,new File(c.getCacheDir(),"external-pack-"+UUID.randomUUID()));}
    ModelBundle model;
    if(args!=null&&args.containsKey("bundle")){
      try(InputStream in=new FileInputStream(new File(c.getFilesDir(),args.getString("bundle")))){model=ModelBundle.importZip(c,in);}
    }else model=ModelBundle.smoke(c);
    String id=model.manifest.getString("fixture_id");
    try{ModelBundle.load(model.directory,"wrong-abi");throw new AssertionError("Wrong ABI accepted");}catch(IOException expected){}
    JSONObject original=new JSONObject(model.manifest.toString());JSONObject bad=new JSONObject(original.toString());bad.put("runtime_revision","wrong");
    File temporary=new File(c.getCacheDir(),"bad-"+UUID.randomUUID());temporary.mkdirs();
    try(FileInputStream in=new FileInputStream(model.model);FileOutputStream out=new FileOutputStream(new File(temporary,"model.vmfb"))){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)out.write(b,0,n);}
    write(new File(temporary,"manifest.json"),bad.toString());
    try{ModelBundle.load(temporary,Build.SUPPORTED_ABIS[0]);throw new AssertionError("Wrong runtime accepted");}catch(IOException expected){}
    for(Object revision:new Object[]{null,JSONObject.NULL,13,"","3.13.0","e4a3b0405d7d23554da26403658d0e8c3c5ecf25"}){
      JSONObject invalid=new JSONObject(original.toString());JSONObject settings=invalid.getJSONObject("compilation_settings");if(revision==null)settings.remove("compiler_revision");else settings.put("compiler_revision",revision);
      write(new File(temporary,"manifest.json"),invalid.toString());
      try{ModelBundle.load(temporary,Build.SUPPORTED_ABIS[0]);throw new AssertionError("Bad compiler revision accepted");}catch(IOException expected){check(expected.getMessage().contains(Fixtures.REVISION),"Expected revision missing from error");}
    }
    bad=new JSONObject(original.toString());bad.put("model_sha256","bad");write(new File(temporary,"manifest.json"),bad.toString());
    try{ModelBundle.load(temporary,Build.SUPPORTED_ABIS[0]);throw new AssertionError("Wrong checksum accepted");}catch(IOException expected){}
    // Correct manifest hash cannot make invalid VMFB content executable.
    if(Fixtures.ADD.equals(id)){
      write(new File(temporary,"model.vmfb"),"not a VMFB");
      bad=new JSONObject(original.toString());bad.put("model_sha256",Core.sha256(new File(temporary,"model.vmfb")));
      write(new File(temporary,"manifest.json"),bad.toString());
      JSONObject failed=serviceRun(c,ModelBundle.load(temporary,Build.SUPPORTED_ABIS[0]),false);
      check("FAILED".equals(failed.optString("status")),"Invalid VMFB did not fail cleanly");
      check(!Reports.markdown(failed).contains("| Median ms |"),"Failed run has timing summary");
    }
    Core.delete(temporary);
    if(Fixtures.ADD.equals(id)||(args!=null&&args.containsKey("fixturepack"))){
      JSONArray selection=new JSONArray();for(FixturePack.Case item:pack.cases)selection.put(new JSONObject().put("directory",pack.directory.getAbsolutePath()).put("id",item.id));
      JSONObject batch=serviceRun(c,model,false,selection);
      check("COMPLETE".equals(batch.getString("status")),"Batch incomplete: "+batch);
      check(batch.getJSONArray("cases").length()==pack.cases.size(),"Batch cases missing");
      for(int i=0;i<pack.cases.size();i++){JSONObject row=batch.getJSONArray("cases").getJSONObject(i);check(row.getJSONArray("samples_ms").length()==50,"Case samples missing");check("PASS".equals(row.getString("agreement")),"Case agreement failed");check(row.getString("fixture_id").equals(pack.cases.get(i).id),"Wrong case selected");}
      check(!batch.has("median_ms"),"Batch has misleading aggregate latency");
      if(Fixtures.ADD.equals(id)){JSONObject stopped=serviceRun(c,model,true,selection);check(!"COMPLETE".equals(stopped.getString("status")),"Cancelled batch complete");}
      File bd=new File(c.getCacheDir(),"batch-export");Reports.save(bd,batch);ByteArrayOutputStream bz=new ByteArrayOutputStream();Reports.export(bd,bz);
      Set<String> paths=new HashSet<>();try(ZipInputStream zi=new ZipInputStream(new ByteArrayInputStream(bz.toByteArray()))){ZipEntry e;while((e=zi.getNextEntry())!=null)paths.add(e.getName());}
      check(paths.contains("cases/1/samples.csv")&&paths.contains("cases/"+pack.cases.size()+"/samples.csv"),"Per-case exports missing");
    }
    JSONObject r=serviceRun(c,model,false);
    check("COMPLETE".equals(r.getString("status")),"Run failed: "+r);
    check("PASS".equals(r.getString("agreement")),"Correctness failed: "+r);
    check(r.getJSONArray("samples_ms").length()==50,"Missing measured samples");
    ByteArrayOutputStream zip=new ByteArrayOutputStream();File dir=new File(c.getFilesDir(),"integration-result");Reports.save(dir,r);Reports.export(dir,zip);
    Set<String> entries=new HashSet<>();try(ZipInputStream z=new ZipInputStream(new ByteArrayInputStream(zip.toByteArray()))){ZipEntry e;while((e=z.getNextEntry())!=null)entries.add(e.getName());}
    check(entries.equals(new HashSet<>(Arrays.asList("report.md","results.json","samples.csv"))),"Missing export files");
    if(Fixtures.ADD.equals(id)){
      JSONObject cancelled=serviceRun(c,model,true);check(!"COMPLETE".equals(cancelled.optString("status")),"Cancelled run reported complete");
      check(!Reports.markdown(cancelled).contains("| Median ms |"),"Incomplete run has benchmark summary");
    }
    result.putString("stream","PASS: "+id+"; fixture import/rejection, pack selection, batch execution/export/cancellation; ABI/runtime/hash validation, separate-process run, 50 samples, output agreement, export"+(Fixtures.ADD.equals(id)?", cancellation":"")+"\nMedian: "+r.getDouble("median_ms")+" ms\n");finish(Activity.RESULT_OK,result);
  }catch(Throwable e){result.putString("stream","FAIL: "+android.util.Log.getStackTraceString(e));finish(Activity.RESULT_CANCELED,result);}}
  private static void write(File f,String s)throws Exception{try(FileOutputStream o=new FileOutputStream(f)){o.write(s.getBytes("UTF-8"));}}
  private JSONObject serviceRun(Context c,ModelBundle model,boolean cancel)throws Exception{
    return serviceRun(c,model,cancel,null);
  }
  private JSONObject serviceRun(Context c,ModelBundle model,boolean cancel,JSONArray selection)throws Exception{
    File run=new File(c.getFilesDir(),"tests/"+UUID.randomUUID());CountDownLatch done=new CountDownLatch(1);AtomicReference<Messenger> remote=new AtomicReference<>();AtomicReference<String> failure=new AtomicReference<>();AtomicBoolean sentCancel=new AtomicBoolean();
    Messenger replies=new Messenger(new Handler(Looper.getMainLooper()){@Override public void handleMessage(Message m){
      if(cancel&&m.what==BenchmarkService.PROGRESS&&sentCancel.compareAndSet(false,true)){try{remote.get().send(Message.obtain(null,BenchmarkService.CANCEL));}catch(Exception e){failure.set(e.toString());done.countDown();}}
      if(m.what==BenchmarkService.DONE)done.countDown();
    }});
    ServiceConnection connection=new ServiceConnection(){public void onServiceConnected(ComponentName n,IBinder b){try{Messenger endpoint=new Messenger(b);remote.set(endpoint);Message m=Message.obtain(null,BenchmarkService.START);Bundle d=new Bundle();d.putString("model",model.directory.getAbsolutePath());d.putString("run",run.getAbsolutePath());if(selection!=null)d.putString("fixtures",selection.toString());m.setData(d);m.replyTo=replies;endpoint.send(m);}catch(Exception e){failure.set(e.toString());done.countDown();}}public void onServiceDisconnected(ComponentName n){failure.set("Native service process crashed");done.countDown();}};
    check(c.bindService(new Intent(c,BenchmarkService.class),connection,Context.BIND_AUTO_CREATE),"bind failed");
    try{check(done.await(600,TimeUnit.SECONDS),"benchmark timeout");check(failure.get()==null,"service failure: "+failure.get());return new JSONObject(Fixtures.text(new File(run,"results.json")));}finally{c.unbindService(connection);}
  }
}
