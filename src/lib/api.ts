export interface JsonErrorPayload {
  error?: string;
  detail?: string;
}

/**
 * Safely parses an API response as JSON.
 * Verifies Content-Type before invoking response.json() so HTML error pages
 * (e.g., 413 Payload Too Large, 502/504 gateway errors, or SPA fallback HTML)
 * produce clear, actionable error messages instead of SyntaxError exceptions.
 */
export async function readJsonResponse<T>(
  res: Response,
  fallbackError = 'Request failed'
): Promise<T> {
  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const isJson = contentType.includes('application/json') || contentType.includes('+json');

  if (!isJson) {
    const rawText = await res.text().catch(() => '');
    const snippet = rawText.trim().slice(0, 140).replace(/\s+/g, ' ');
    const looksLikeHtml =
      contentType.includes('text/html') || /^<!doctype\s+html|^<html/i.test(snippet);

    if (res.status === 413) {
      throw new Error(
        'The uploaded request exceeded the server payload limit (HTTP 413). Use chunked dataset upload or try a smaller batch.'
      );
    }
    if (res.status === 502 || res.status === 503 || res.status === 504) {
      throw new Error(
        `The backend server returned an unavailable response (HTTP ${res.status}). Please retry in a moment.`
      );
    }
    if (looksLikeHtml) {
      throw new Error(
        `Server returned HTML instead of JSON (HTTP ${res.status}). Check that the API route is running and the payload size is within limits.`
      );
    }
    throw new Error(
      `${fallbackError} (HTTP ${res.status}${snippet ? `: ${snippet}` : ''})`
    );
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new Error(
      `Server returned malformed JSON (HTTP ${res.status}). ${fallbackError}`
    );
  }

  return data as T;
}

export async function fetchJson<T>(
  url: string,
  init?: RequestInit,
  fallbackError = 'Request failed'
): Promise<T> {
  const res = await fetch(url, init);
  const data = await readJsonResponse<T & JsonErrorPayload>(res, fallbackError);
  if (!res.ok) {
    throw new Error(data.error || data.detail || `${fallbackError} (HTTP ${res.status})`);
  }
  return data;
}
