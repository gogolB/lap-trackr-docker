import { useEffect, useState } from "react";
import { fetchAuthedBlob } from "../api/client";

interface AuthedImageState {
  objectUrl: string | null;
  isLoading: boolean;
  error: Error | null;
}

/**
 * Fetch a protected image with the Authorization header and expose it as an
 * object URL suitable for an <img src>. Avoids leaking the JWT into the URL
 * (access logs, browser history, Referer). The object URL is revoked when the
 * source URL changes or the component unmounts.
 */
export function useAuthedImage(url: string | null): AuthedImageState {
  const [state, setState] = useState<AuthedImageState>({
    objectUrl: null,
    isLoading: url !== null,
    error: null,
  });

  useEffect(() => {
    if (!url) {
      setState({ objectUrl: null, isLoading: false, error: null });
      return;
    }

    let cancelled = false;
    let objectUrl: string | null = null;

    setState({ objectUrl: null, isLoading: true, error: null });

    fetchAuthedBlob(url)
      .then((blob) => {
        if (cancelled) return;
        objectUrl = URL.createObjectURL(blob);
        setState({ objectUrl, isLoading: false, error: null });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setState({
          objectUrl: null,
          isLoading: false,
          error: err instanceof Error ? err : new Error(String(err)),
        });
      });

    return () => {
      cancelled = true;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [url]);

  return state;
}
