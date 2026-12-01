package org.cs521.benchmark;
import java.io.*;
import java.util.*;
import java.util.zip.*;
import org.json.*;
public final class Reports {
  public static void save(File dir,JSONObject r)throws Exception{
    dir.mkdirs();File temp=new File(dir,"results.tmp");try(Writer w=new OutputStreamWriter(new FileOutputStream(temp),"UTF-8")){w.write(r.toString(2));}
    if(!temp.renameTo(new File(dir,"results.json")))throw new IOException("Could not save results");
    try(Writer w=new OutputStreamWriter(new FileOutputStream(new File(dir,"report.md")),"UTF-8")){w.write(markdown(r));}
  }
  private static String safe(Object v){return String.valueOf(v).replace("\n"," ").replace("\r"," ").replace("|","/").replace("`", "'");}
  private static String num(double v){return String.format(Locale.ROOT,"%.3f",v);}
  public static String markdown(JSONObject r)throws Exception{
    if(r.has("cases")){
      StringBuilder batch=new StringBuilder("# Fixture batch\n\nStatus: "+safe(r.optString("status"))+"\n\nEach case has its own warmups and measurements. No aggregate latency is calculated.\n");
      if(r.has("error"))batch.append("\nReason: ").append(safe(r.get("error"))).append('\n');
      JSONArray cases=r.getJSONArray("cases");for(int i=0;i<cases.length();i++)batch.append("\n## Case ").append(i+1).append("\n\n").append(markdown(cases.getJSONObject(i)));
      return batch.toString();
    }
    StringBuilder b=new StringBuilder("# Android DBNet / IREE CPU benchmark\n\n");
    for(String key:new String[]{"model_name","variant","device","android","abi","app_version","runtime_revision","fixture_id","fixture_pack_id","fixture_contract","input_shape","workers","preset","warmups_completed","measurements_completed","model_sha256","input_sha256","reference_sha256","output_sha256","started_utc","finished_utc"})if(r.has(key))b.append("- ").append(key).append(": ").append(safe(r.get(key))).append('\n');
    b.append("\n## Outcomes\n\n- Completion: ").append(r.optString("status","UNKNOWN"));
    b.append("\n- Execution: ").append(r.optString("execution","NOT EVALUATED"));
    b.append("\n- Numerical agreement: ").append(r.optString("agreement","NOT EVALUATED"));
    b.append("\n- Labeled detection quality: NOT EVALUATED\n");
    if(r.has("error"))b.append("\nReason: ").append(safe(r.get("error"))).append('\n');
    if(r.has("max_absolute_difference"))b.append("\nMaximum absolute difference: ").append(r.get("max_absolute_difference")).append("; rtol=1e-4, atol=1e-4 (addition requires exact agreement).\n");
    if("COMPLETE".equals(r.optString("status"))){
      b.append("\n## Warm invocation timings\n\n| Median ms | p95 ms | Minimum ms | Maximum ms |\n| ---: | ---: | ---: | ---: |\n| ")
       .append(num(r.getDouble("median_ms"))).append(" | ").append(num(r.getDouble("p95_ms"))).append(" | ").append(num(r.getDouble("min_ms"))).append(" | ").append(num(r.getDouble("max_ms"))).append(" |\n");
    }else b.append("\nNo completed benchmark summary. Partial samples, if any, are retained in JSON/CSV.\n");
    b.append("\n## Measurement context\n\nSynchronous IREE local-task invocation, two workers, inputs prepared before timing. Native monotonic clock; p95 uses nearest rank. Excludes loading, prior-output release, input preparation, output readback, correctness comparison, and rendering. Internal invocation allocations remain included.\n");
    b.append("\nThermal status before/after: ").append(r.optInt("thermal_start",-1)).append(" / ").append(r.optInt("thermal_end",-1)).append(" (Android codes: 0 none, 1 light, 2 moderate, 3 severe, 4 critical, 5 emergency, 6 shutdown; -1 unavailable).\n");
    if(r.optInt("thermal_start",-1)>0||r.optInt("thermal_end",-1)>0)b.append("\nThermal throttling may affect comparisons; repeat under comparable conditions.\n");
    b.append("\nOne fixed fixture checks numerical agreement, not detection precision/recall/F1. Emulator results do not establish physical-phone performance. Compare only identical fixtures, devices, runtimes, and presets. Compilation metadata and every raw sample are in results.json.\n");return b.toString();
  }
  public static void export(File dir,OutputStream stream)throws Exception{
    JSONObject r=new JSONObject(Fixtures.text(new File(dir,"results.json")));
    try(ZipOutputStream z=new ZipOutputStream(stream)){
      put(z,"report.md",markdown(r));put(z,"results.json",r.toString(2));
      if(r.has("cases")){JSONArray cases=r.getJSONArray("cases");for(int i=0;i<cases.length();i++){JSONObject c=cases.getJSONObject(i);String prefix="cases/"+(i+1)+"/";put(z,prefix+"results.json",c.toString(2));put(z,prefix+"report.md",markdown(c));put(z,prefix+"samples.csv",csv(c));putOutput(z,new File(dir,prefix+"output.f32"),prefix+"output.f32",c);}}
      else{put(z,"samples.csv",csv(r));putOutput(z,new File(dir,"output.f32"),"output.f32",r);}
    }
  }
  private static String csv(JSONObject r)throws Exception{StringBuilder csv=new StringBuilder("invocation,milliseconds\n");JSONArray a=r.optJSONArray("samples_ms");if(a!=null)for(int i=0;i<a.length();i++)csv.append(i+1).append(',').append(a.getDouble(i)).append('\n');return csv.toString();}
  private static void putOutput(ZipOutputStream z,File file,String name,JSONObject r)throws Exception{
    if(!r.has("output_sha256"))return;
    if(file.length()!=61440L*4||!Core.sha256(file).equals(r.getString("output_sha256")))throw new IOException("Output map missing or changed");
    z.putNextEntry(new ZipEntry(name));try(FileInputStream in=new FileInputStream(file)){byte[] bytes=new byte[8192];int n;while((n=in.read(bytes))!=-1)z.write(bytes,0,n);}z.closeEntry();
  }
  private static void put(ZipOutputStream z,String name,String s)throws IOException{z.putNextEntry(new ZipEntry(name));z.write(s.getBytes("UTF-8"));z.closeEntry();}
}
