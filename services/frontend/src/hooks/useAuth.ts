import {
  createContext,
  useContext,
  useState,
  useEffect,
  useCallback,
  useMemo,
  useRef,
  type ReactNode,
} from "react";
import { createElement } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import {
  login as apiLogin,
  register as apiRegister,
  getMe,
  getToken,
  clearToken,
  setAuthFailureHandler,
  type User,
} from "../api/client";

interface AuthContextType {
  user: User | null;
  token: string | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (username: string, password: string) => Promise<void>;
  register: (username: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextType | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [token, setTokenState] = useState<string | null>(getToken());
  const [isLoading, setIsLoading] = useState(true);
  const navigate = useNavigate();
  const location = useLocation();

  // Track the current location in a ref so the auth-failure handler always
  // captures the latest route without re-registering on every navigation.
  const locationRef = useRef(location);
  locationRef.current = location;

  // Handle 401s from the API client: log out once and redirect via the
  // router (preserving the attempted location for redirect-after-login).
  // Idempotent — concurrent 401s trigger exactly one navigation because the
  // first invocation clears the token and later ones no-op.
  useEffect(() => {
    setAuthFailureHandler(() => {
      if (!getToken()) return; // already logged out
      clearToken();
      setUser(null);
      setTokenState(null);
      navigate("/login", {
        state: { from: locationRef.current },
        replace: true,
      });
    });
    return () => setAuthFailureHandler(null);
  }, [navigate]);

  useEffect(() => {
    const existingToken = getToken();
    if (existingToken) {
      getMe()
        .then((userData) => {
          setUser(userData);
          setTokenState(existingToken);
        })
        .catch(() => {
          clearToken();
          setUser(null);
          setTokenState(null);
        })
        .finally(() => setIsLoading(false));
    } else {
      setIsLoading(false);
    }
  }, []);

  const login = useCallback(async (username: string, password: string) => {
    const res = await apiLogin(username, password);
    try {
      const userData = await getMe();
      setTokenState(res.access_token);
      setUser(userData);
    } catch (err) {
      clearToken();
      throw err;
    }
  }, []);

  const register = useCallback(
    async (username: string, password: string) => {
      await apiRegister(username, password);
      // After registration, automatically log in
      await login(username, password);
    },
    [login]
  );

  const logout = useCallback(() => {
    clearToken();
    setUser(null);
    setTokenState(null);
  }, []);

  // Memoized so re-renders from navigation (useLocation) don't churn consumers
  const value: AuthContextType = useMemo(
    () => ({
      user,
      token,
      isAuthenticated: !!user && !!token,
      isLoading,
      login,
      register,
      logout,
    }),
    [user, token, isLoading, login, register, logout]
  );

  return createElement(AuthContext.Provider, { value }, children);
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
}
