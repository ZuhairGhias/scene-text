package org.cs521.benchmark;
public final class NativeEngine {
  static {System.loadLibrary("benchmark");}
  public static native long open(String model,String entry,float[][] inputs,int[] shape);
  public static native double invoke(long handle);
  public static native float[] readOutput(long handle,int[] shape);
  public static native void close(long handle);
}
