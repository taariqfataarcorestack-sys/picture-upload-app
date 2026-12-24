import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'com.picturestudio.app',
  appName: 'Picture Studio',
  webDir: 'dist-web',
  server: {
    androidScheme: 'https',
  },
  android: {
    allowMixedContent: true,
    backgroundColor: '#0A0B0E',
  },
};

export default config;
