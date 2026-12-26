import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Link from '@mui/material/Link';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';

const hub = 'https://huggingface.co';
const initial = hub + '/collections/Cheblan/faf-quantizations';
const repoId = /^[\w-]{1,96}\/[\w-][\w.-]{0,95}$/;

function collectionPath(value) {
  const path = value.trim().split(/[?#]/, 1)[0];
  return /^https:\/\/(?:huggingface|hf)\.co\/collections\/([\w-]{1,96}\/[\w-][\w.-]{0,255})\/?$/i.exec(path)?.[1];
}

function repositories(data) {
  if (!Array.isArray(data?.items)) throw new Error();
  const repos = new Set();
  for (const item of data.items) {
    if (item?.type !== 'model' || item.private) continue;
    const id = item.id;
    if (typeof id === 'string' && repoId.test(id) && !/\.\.|--|\.git$|[.-]$/.test(id)) repos.add(id);
  }
  return [...repos];
}

export default function CollectionBrowser({ models, onClose, initialURL, remember }) {
  const [url, setUrl] = useState(initialURL ?? initial);
  const [result, setResult] = useState(null);
  const request = useRef(null);
  const path = collectionPath(url);
  // Collection data can only select a pinned catalog entry.
  const catalog = new Map(models.map((m) => [m.repo, m]));
  const available = result?.repos?.filter((repo) => catalog.has(repo)).length;
  useEffect(() => () => request.current?.abort(), []);

  async function load(event) {
    event.preventDefault();
    if (!path || result?.loading) return;
    remember(hub + '/collections/' + path);
    const controller = new AbortController();
    request.current = controller;
    setResult({ loading: true });
    try {
      const response = await fetch(hub + '/api/collections/' + path, {
        credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error',
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]),
      });
      if (!response.ok) throw new Error();
      const repos = repositories(await response.json());
      // Keep the collection order within each group, with supported models first.
      repos.sort((a, b) => Number(catalog.has(b)) - Number(catalog.has(a)));
      if (!controller.signal.aborted) setResult({ repos });
    } catch {
      if (!controller.signal.aborted) setResult({ error: true });
    }
  }

  return (
    <Box
      component="form"
      onSubmit={load}
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.stopPropagation();
          onClose();
        }
      }}
      sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 1.5, pt: 1, '& button': { minHeight: 44 } }}
    >
      <TextField
        label="Collection URL"
        value={url}
        onChange={(event) => {
          request.current?.abort();
          setUrl(event.target.value);
          setResult(null);
        }}
        error={Boolean(url && !path)}
        helperText={path || 'Use https://huggingface.co/collections/owner/name'}
        slotProps={{ htmlInput: { inputMode: 'url', spellCheck: false, autoComplete: 'off' } }}
      />
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, flexWrap: 'wrap' }}>
        <Button type="submit" variant="tonal" size="small" disabled={!path} loading={result?.loading}>
          {result?.error ? 'Retry' : 'Load collection'}
        </Button>
        {path && <Link variant="body2" target="_blank" rel="noreferrer" href={hub + '/collections/' + path}>Open on Hugging Face</Link>}
      </Box>
      {result?.error && <Typography role="alert" color="error" variant="body2">Could not load this collection. Check the URL and your connection.</Typography>}
      {result?.repos && (
        <>
          <Typography role="status" variant="body2">
            {!result.repos.length ? 'No public models in this collection.'
              : available ? `${available} of ${result.repos.length} models available in faf. Select one to review the files.`
              : 'None of these models are in the faf download catalog.'}
          </Typography>
          <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0 }}>
            {result.repos.map((repo) => {
              const model = catalog.get(repo);
              return (
                <Box component="li" key={repo} sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.5,
                  '& + li': { borderTop: '1px solid', borderColor: 'md.outlineVariant' } }}>
                  <Link variant="body2" sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', minHeight: 44 }} href={hub + '/' + repo} target="_blank" rel="noreferrer">{repo}</Link>
                  {model && <Button size="small" aria-label={`Select ${model.name}`} onClick={() => onClose(model.id)}>Select</Button>}
                </Box>
              );
            })}
          </Box>
        </>
      )}
    </Box>
  );
}
