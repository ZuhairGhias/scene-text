package org.cs521.benchmark;
import android.content.*;
import android.graphics.Color;
import android.view.View;
import android.widget.*;
import java.io.*;
import java.util.*;
import org.json.*;

/** Pack-first selection; individual cases stay behind an expandable control. */
public final class FixtureSelector extends LinearLayout {
  private final List<FixturePack> packs=new ArrayList<>();
  private final Set<String> chosen=new LinkedHashSet<>(),expanded=new HashSet<>();
  private final List<View> controls=new ArrayList<>();
  private String contract="";private boolean builtIn=true,available=true;
  private Runnable changed=()->{};
  public FixtureSelector(Context c){super(c);setOrientation(VERTICAL);}
  public void onChanged(Runnable callback){changed=callback;}
  public void reload()throws Exception{
    packs.clear();File root=new File(getContext().getFilesDir(),"fixtures");File[] dirs=root.listFiles();
    if(dirs!=null){Arrays.sort(dirs);for(File dir:dirs)packs.add(FixturePack.load(dir));}
    render();
  }
  public void model(String value){contract=value;chosen.clear();builtIn=true;render();changed.run();}
  public boolean hasSelection(){return !contract.isEmpty()&&(builtIn||!chosen.isEmpty());}
  public JSONArray selection()throws Exception{
    if(builtIn)return null;JSONArray result=new JSONArray();
    for(FixturePack p:packs)for(FixturePack.Case c:p.cases)if(chosen.contains(key(p,c)))result.put(new JSONObject().put("directory",p.directory.getAbsolutePath()).put("id",c.id));
    return result;
  }
  private static String key(FixturePack p,FixturePack.Case c){return p.id+"/"+c.id;}
  public void available(boolean enabled){available=enabled;for(View v:controls)v.setEnabled(enabled);}
  private void style(TextView view){view.setTextColor(Color.WHITE);view.setTextSize(14);view.setSingleLine(false);view.setMinHeight((int)(48*getResources().getDisplayMetrics().density));view.setPadding(8,8,8,8);view.setLayoutParams(new LayoutParams(-1,-2));}
  private void addControl(TextView v){style(v);controls.add(v);addView(v);}
  private void render(){
    removeAllViews();controls.clear();
    CheckBox standard=new CheckBox(getContext());standard.setText("Built-in reference case");standard.setChecked(builtIn);addControl(standard);
    standard.setOnClickListener(v->{builtIn=standard.isChecked();if(builtIn)chosen.clear();render();changed.run();});
    for(FixturePack p:packs){
      List<FixturePack.Case> compatible=new ArrayList<>();for(FixturePack.Case c:p.cases)if(c.compatible(contract))compatible.add(c);
      if(compatible.isEmpty())continue;
      int count=0;for(FixturePack.Case c:compatible)if(chosen.contains(key(p,c)))count++;
      CheckBox pack=new CheckBox(getContext());pack.setText(p.name+" · "+count+" / "+compatible.size()+" selected");pack.setChecked(count==compatible.size());addControl(pack);
      pack.setOnClickListener(v->{boolean select=pack.isChecked();for(FixturePack.Case c:compatible){if(select)chosen.add(key(p,c));else chosen.remove(key(p,c));}if(select)builtIn=false;render();changed.run();});
      Button all=new Button(getContext());all.setAllCaps(false);all.setText("Select all / clear all");addControl(all);
      all.setOnClickListener(v->{boolean select=false;for(FixturePack.Case c:compatible)if(!chosen.contains(key(p,c)))select=true;for(FixturePack.Case c:compatible){if(select)chosen.add(key(p,c));else chosen.remove(key(p,c));}if(select)builtIn=false;render();changed.run();});
      Button details=new Button(getContext());details.setAllCaps(false);details.setText(expanded.contains(p.id)?"Hide individual tests":"Choose individual tests");addControl(details);
      details.setOnClickListener(v->{if(!expanded.add(p.id))expanded.remove(p.id);render();});
      if(expanded.contains(p.id))for(FixturePack.Case c:compatible){
        CheckBox row=new CheckBox(getContext());row.setText("    "+c.name);row.setChecked(chosen.contains(key(p,c)));addControl(row);
        row.setOnClickListener(v->{if(row.isChecked()){chosen.add(key(p,c));builtIn=false;}else chosen.remove(key(p,c));render();changed.run();});
      }
    }
    available(available);
  }
}
