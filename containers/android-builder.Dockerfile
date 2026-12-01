FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

ARG NDK_SHA1=e27dcb9c8bcaa77b78ff68c3f23abcf6867959eb
ARG NDK_URL=https://dl.google.com/android/repository/android-ndk-r25b-linux.zip

ENV ANDROID_NDK=/opt/android-ndk-r25b \
    CMAKE_GENERATOR=Ninja \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git unzip \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir cmake==3.29.3 ninja==1.11.1.4

RUN curl --fail --location --retry 3 "$NDK_URL" -o /tmp/android-ndk.zip \
 && echo "$NDK_SHA1  /tmp/android-ndk.zip" | sha1sum --check - \
 && unzip -q /tmp/android-ndk.zip -d /opt \
 && rm /tmp/android-ndk.zip

COPY containers/build-android-runtime.sh /usr/local/bin/build-android-runtime
RUN chmod 755 /usr/local/bin/build-android-runtime

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/build-android-runtime"]
