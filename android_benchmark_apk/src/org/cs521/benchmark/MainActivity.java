package org.cs521.benchmark;
import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;

public class MainActivity extends Activity {
  private final ExecutorService io=Executors.newSingleThreadExecutor();
  private final Handler ui=new Handler(Looper.getMainLooper());
  private TextView status,selection,summary;private Button run,smoke,load,export,cancel;
  private FixtureSelector fixtureSelector;private Button importFixtures;private String pendingFixtures;
  private ModelBundle selected;private File resultDir;private boolean running=false,bound=false,importing=false;
  private Messenger service;private String cancelReason="";
  private final Messenger replies=new Messenger(new Handler(Looper.getMainLooper()){
    public void handleMessage(Message m){if(m.what==BenchmarkService.PROGRESS)status.setText(m.getData().getString("text"));else if(m.what==BenchmarkService.DONE)finishRun();}
  });
  private ModelBundle pending;
  private final ServiceConnection connection=new ServiceConnection(){
    public void onServiceConnected(ComponentName n,IBinder b){service=new Messenger(b);if(running&&pending!=null){Message m=Message.obtain(null,BenchmarkService.START);m.replyTo=replies;Bundle d=new Bundle();d.putString("model",pending.directory.getAbsolutePath());d.putString("run",resultDir.getAbsolutePath());if(pendingFixtures!=null)d.putString("fixtures",pendingFixtures);m.setData(d);try{service.send(m);}catch(RemoteException e){interrupted("Cannot start benchmark service");}}}
    public void onServiceDisconnected(ComponentName n){service=null;if(running)interrupted(cancelReason.isEmpty()?"Benchmark process exited or exceeded the 120-second operation timeout":cancelReason);}
    public void onBindingDied(ComponentName n){onServiceDisconnected(n);}
    public void onNullBinding(ComponentName n){interrupted("Benchmark service unavailable");}
  };
  @Override public void onCreate(Bundle state){
    super.onCreate(state);getWindow().setStatusBarColor(Color.rgb(16,25,42));getWindow().setNavigationBarColor(Color.rgb(16,25,42));
    ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setBackgroundColor(Color.rgb(16,25,42));
    LinearLayout page=new LinearLayout(this);page.setOrientation(LinearLayout.VERTICAL);int gutter=dp(12);page.setPadding(gutter,gutter,gutter,gutter);scroll.addView(page);
    TextView eyebrow=text("CS521  /  ON-DEVICE LAB",12,Color.rgb(100,220,196));page.addView(eyebrow);
    TextView title=text("Model benchmark",30,Color.WHITE);title.setTypeface(null,Typeface.BOLD);margin(page,title,12);
    margin(page,text("Import a model and select test packs.\nExport results for each test.",16,Color.rgb(179,192,212)),8);
    margin(page,text("LOCAL-TASK   ·   2 WORKERS   ·   OFFLINE",11,Color.rgb(100,220,196)),20);
    selection=text("No model selected\nImport a compatible .zip bundle, or try the built-in addition test.",16,Color.WHITE);card(page,selection);
    load=button("Import model bundle",false);page.addView(load);load.setOnClickListener(v->{Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.setType("*/*");i.addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(i,10);});
    importFixtures=button("Import test pack",false);page.addView(importFixtures);importFixtures.setOnClickListener(v->{Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.setType("*/*");i.addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(i,12);});
    fixtureSelector=new FixtureSelector(this);page.addView(fixtureSelector);fixtureSelector.onChanged(()->controls());
    run=button("Run selected tests",true);page.addView(run);run.setOnClickListener(v->{if(selected!=null)try{JSONArray cases=fixtureSelector.selection();pendingFixtures=cases==null?null:cases.toString();start(selected);}catch(Exception e){showError(e);}});
    smoke=button("Run built-in addition test",false);page.addView(smoke);smoke.setOnClickListener(v->{try{pendingFixtures=null;start(ModelBundle.smoke(this));}catch(Exception e){showError(e);}});
    status=text("Ready",18,Color.rgb(100,220,196));margin(page,status,20);
    summary=text("Preset: 10 warmups + 50 measurements\nChecks numerical agreement before timing.\nKeep the app open while the test runs.",14,Color.rgb(179,192,212));card(page,summary);
    cancel=button("Cancel run",false);page.addView(cancel);cancel.setOnClickListener(v->cancel("Cancelled by user"));
    export=button("Export report ZIP",false);page.addView(export);export.setOnClickListener(v->{Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT);i.setType("application/zip");i.addCategory(Intent.CATEGORY_OPENABLE);i.putExtra(Intent.EXTRA_TITLE,"benchmark-"+System.currentTimeMillis()+".zip");startActivityForResult(i,11);});
    margin(page,text("Model invocation timing only. This fixture does not measure labeled detection accuracy. Install model bundles only from your team.",12,Color.rgb(145,160,183)),16);
    setContentView(scroll);try{fixtureSelector.reload();}catch(Exception e){showError(e);}restore();if(selected!=null)fixtureSelector.model(selected.manifest.optString("fixture_id"));controls();
  }
  private int dp(int n){return (int)(n*getResources().getDisplayMetrics().density+.5f);}
  private TextView text(String s,int size,int color){TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);t.setLineSpacing(dp(3),1);return t;}
  private void margin(LinearLayout p,View v,int top){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.topMargin=dp(top);p.addView(v,lp);}
  private void card(LinearLayout p,TextView v){GradientDrawable bg=new GradientDrawable();bg.setColor(Color.rgb(28,41,61));bg.setCornerRadius(dp(12));v.setBackground(bg);v.setPadding(dp(16),dp(16),dp(16),dp(16));margin(p,v,16);}
  private Button button(String label,boolean primary){Button b=new Button(this);b.setText(label);b.setAllCaps(false);b.setTextSize(15);b.setSingleLine(false);b.setPadding(dp(12),dp(10),dp(12),dp(10));b.setMinHeight(dp(52));b.setTextColor(primary?Color.rgb(16,25,42):Color.WHITE);GradientDrawable bg=new GradientDrawable();bg.setColor(primary?Color.rgb(100,220,196):Color.rgb(44,60,82));bg.setCornerRadius(dp(10));b.setBackground(bg);LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.topMargin=dp(10);b.setLayoutParams(lp);return b;}
  private void controls(){if(run==null)return;fixtureSelector.available(!running&&!importing);importFixtures.setEnabled(!running&&!importing);load.setEnabled(!running&&!importing);run.setEnabled(!running&&!importing&&selected!=null&&fixtureSelector.hasSelection());smoke.setEnabled(!running&&!importing);cancel.setEnabled(running);export.setEnabled(!running&&resultDir!=null&&new File(resultDir,"results.json").isFile());for(Button b:new Button[]{load,run,smoke,cancel,export})b.setAlpha(b.isEnabled()?1f:.4f);}
  private void restore(){
    String model=getPreferences(0).getString("model",null);if(model!=null)try{selected=ModelBundle.load(new File(model),Build.SUPPORTED_ABIS[0]);selection.setText(selected.manifest.getString("name")+"\n"+selected.manifest.getString("variant")+" · "+Build.SUPPORTED_ABIS[0]);}catch(Exception ignored){}
    String last=getPreferences(0).getString("last",null);if(last!=null){resultDir=new File(last);try{JSONObject r=new JSONObject(Fixtures.text(new File(resultDir,"results.json")));if("RUNNING".equals(r.optString("status"))){r.put("status","INTERRUPTED").put("error","App or benchmark process interrupted");Reports.save(resultDir,r);}showResult(r);}catch(Exception ignored){}}
  }
  private void start(ModelBundle model){
    running=true;cancelReason="";pending=model;resultDir=new File(getFilesDir(),"runs/"+UUID.randomUUID());resultDir.mkdirs();
    getPreferences(0).edit().putString("last",resultDir.getAbsolutePath()).apply();
    try{Reports.save(resultDir,new JSONObject().put("status","RUNNING").put("model_name",model.manifest.getString("name")).put("started_utc",Instant.now().toString()));}catch(Exception e){running=false;showError(e);return;}
    summary.setText("The model is being checked, then warmed up and measured. A complete report requires all 50 measurements.");status.setText("Starting…");controls();getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    bound=bindService(new Intent(this,BenchmarkService.class),connection,Context.BIND_AUTO_CREATE);
    if(!bound)interrupted("Could not bind benchmark service");
  }
  private void cancel(String reason){if(!running)return;cancelReason=reason;status.setText("Stopping…");try{if(service!=null)service.send(Message.obtain(null,BenchmarkService.CANCEL));else interrupted(reason);}catch(Exception e){interrupted(reason);}}
  private void interrupted(String reason){
    if(!running)return;
    try{JSONObject r=new File(resultDir,"results.json").isFile()?new JSONObject(Fixtures.text(new File(resultDir,"results.json"))):new JSONObject();if(!"COMPLETE".equals(r.optString("status")))r.put("status","INTERRUPTED").put("error",reason).put("finished_utc",Instant.now().toString());Reports.save(resultDir,r);}catch(Exception e){status.setText(reason);}
    finishRun();
  }
  private void finishRun(){running=false;pending=null;getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);if(bound){unbindService(connection);bound=false;}service=null;try{showResult(new JSONObject(Fixtures.text(new File(resultDir,"results.json"))));}catch(Exception e){showError(e);}controls();}
  private void showResult(JSONObject r)throws Exception{
    if(r.has("cases")){JSONArray cases=r.getJSONArray("cases");StringBuilder text=new StringBuilder();for(int i=0;i<cases.length();i++){JSONObject c=cases.getJSONObject(i);text.append(c.optString("fixture_id")).append(": ").append(c.optString("status")).append(" · agreement ").append(c.optString("agreement")).append('\n');}
      status.setText(r.optString("status")+" · "+cases.length()+" / "+r.optInt("selected_cases")+" tests recorded");summary.setText(text.toString()+r.optString("error","")+"\nExport for per-test timing and raw samples.");return;}

    status.setText(r.optString("status","UNKNOWN")+"  ·  agreement "+r.optString("agreement","not evaluated"));
    if("COMPLETE".equals(r.optString("status")))summary.setText(String.format(Locale.ROOT,"Median  %.3f ms\np95  %.3f ms\n\n%s\n50 measured invocations · 2 workers\nExport the report for raw samples and context.",r.getDouble("median_ms"),r.getDouble("p95_ms"),r.optString("model_name")));
    else summary.setText(r.optString("error","No completed benchmark summary available."));
  }
  private void showError(Exception e){status.setText("Could not complete action");summary.setText(e.getMessage()==null?e.toString():e.getMessage());controls();}
  @Override protected void onActivityResult(int request,int result,Intent data){super.onActivityResult(request,result,data);if(result!=RESULT_OK||data==null||data.getData()==null)return;Uri uri=data.getData();
    if(request==10){importing=true;status.setText("Validating bundle…");controls();io.execute(()->{try{ModelBundle m;try(InputStream in=getContentResolver().openInputStream(uri)){m=ModelBundle.importZip(this,in);}ui.post(()->{selected=m;importing=false;getPreferences(0).edit().putString("model",m.directory.getAbsolutePath()).apply();selection.setText(m.manifest.optString("name")+"\n"+m.manifest.optString("variant")+" · "+Build.SUPPORTED_ABIS[0]);fixtureSelector.model(m.manifest.optString("fixture_id"));status.setText("Compatible model ready");controls();});}catch(Exception e){ui.post(()->{importing=false;showError(e);});}});}
    if(request==12){importing=true;status.setText("Validating test pack…");controls();io.execute(()->{File dest=new File(getFilesDir(),"fixtures/"+UUID.randomUUID());try{
      FixturePack pack;try(InputStream in=getContentResolver().openInputStream(uri)){pack=FixturePack.importZip(in,dest);}
      File[] others=dest.getParentFile().listFiles();if(others!=null)for(File other:others)if(!other.equals(dest)&&FixturePack.load(other).id.equals(pack.id))throw new IOException("Pack ID already imported; use a new version ID");
      ui.post(()->{importing=false;try{fixtureSelector.reload();status.setText("Test pack imported. Select a compatible model and pack.");controls();}catch(Exception e){showError(e);}});
    }catch(Exception e){if(dest.exists())Core.delete(dest);ui.post(()->{importing=false;showError(e);});}});}
    if(request==11){File dir=resultDir;io.execute(()->{try{Reports.export(dir,getContentResolver().openOutputStream(uri));ui.post(()->status.setText("Report ZIP exported"));}catch(Exception e){ui.post(()->showError(e));}});}
  }
  @Override protected void onStop(){super.onStop();if(running)cancel("App left foreground");}
  @Override protected void onDestroy(){super.onDestroy();if(bound){unbindService(connection);bound=false;}io.shutdown();}
}
