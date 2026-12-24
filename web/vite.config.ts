import { readFileSync } from 'node:fs';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

/** Numbers in the text come from the benchmark's own output. A missing one stops the build. */
function facts(): Plugin {
  return {
    name: 'facts',
    transformIndexHtml(html: string): string {
      const path = new URL('../bench/results/summary.json', import.meta.url);
      const values = (JSON.parse(readFileSync(path, 'utf8')) as { facts: Record<string, number | string> }).facts;
      return html.replace(/\{\{(\w+)\}\}/g, (_, name: string) => {
        const value = values[name];
        if (value === undefined) throw new Error(`index.html asks for "${name}", which the results don't have`);
        return typeof value === 'number' ? value.toLocaleString('en-CA') : value;
      });
    },
  };
}

/** The styles go into the page itself, so it can't show up without them. */
function inlineStyles(): Plugin {
  return {
    name: 'inline-styles',
    enforce: 'post',
    generateBundle(_, bundle) {
      const page = bundle['index.html'];
      if (page?.type !== 'asset') throw new Error('there is no index.html to put the styles in');
      for (const [name, file] of Object.entries(bundle)) {
        if (!name.endsWith('.css') || file.type !== 'asset') continue;
        const before = String(page.source);
        page.source = before.replace(new RegExp(`<link[^>]+href="/${name}"[^>]*>`), () => `<style>${String(file.source)}</style>`);
        if (page.source === before) throw new Error(`${name} isn't linked from index.html`);
        delete bundle[name];
      }
    },
  };
}

export default defineConfig({
  plugins: [facts(), inlineStyles()],
  build: { target: 'es2022', outDir: 'dist', emptyOutDir: true },
  test: { include: ['test/**/*.test.ts'], environment: 'node' },
});
