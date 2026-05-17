import {
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signInWithPopup,
  signOut,
  updateProfile,
  type User,
} from 'firebase/auth';
import { auth, googleProvider, isFirebaseConfigured } from '@/lib/firebase';

export const authProviderUnavailableMessage = 'Auth provider not configured yet';

interface EmailSignupPayload {
  name: string;
  email: string;
  password: string;
}

interface EmailLoginPayload {
  email: string;
  password: string;
}

export interface AuthResult {
  user: User;
  idToken: string;
}

const requireAuth = () => {
  if (!isFirebaseConfigured() || !auth) {
    throw new Error(authProviderUnavailableMessage);
  }
  return auth;
};

const cleanFirebaseError = (error: unknown): Error => {
  if (!(error instanceof Error)) {
    return new Error('Authentication failed. Please try again.');
  }

  const code = 'code' in error ? String((error as { code?: unknown }).code) : '';
  const messages: Record<string, string> = {
    'auth/email-already-in-use': 'An account already exists for this email.',
    'auth/invalid-email': 'Enter a valid email address.',
    'auth/invalid-credential': 'Invalid email or password.',
    'auth/popup-closed-by-user': 'Google sign-in was cancelled.',
    'auth/too-many-requests': 'Too many attempts. Please wait and try again.',
    'auth/user-disabled': 'This account has been disabled.',
    'auth/user-not-found': 'No account was found for this email.',
    'auth/weak-password': 'Password must be at least 8 characters.',
    'auth/wrong-password': 'Invalid email or password.',
  };

  return new Error(messages[code] || error.message || 'Authentication failed. Please try again.');
};

const withCleanErrors = async <T>(operation: () => Promise<T>): Promise<T> => {
  try {
    return await operation();
  } catch (error) {
    throw cleanFirebaseError(error);
  }
};

const authResult = async (user: User): Promise<AuthResult> => ({
  user,
  idToken: await user.getIdToken(),
});

export const signInWithGoogle = async (): Promise<AuthResult> => {
  const firebaseAuth = requireAuth();
  return withCleanErrors(async () => {
    const credential = await signInWithPopup(firebaseAuth, googleProvider);
    return authResult(credential.user);
  });
};

export const signUpWithEmail = async ({ name, email, password }: EmailSignupPayload): Promise<AuthResult> => {
  const firebaseAuth = requireAuth();
  return withCleanErrors(async () => {
    const credential = await createUserWithEmailAndPassword(firebaseAuth, email, password);
    await updateProfile(credential.user, { displayName: name });
    await credential.user.reload();
    return authResult(credential.user);
  });
};

export const signInWithEmail = async ({ email, password }: EmailLoginPayload): Promise<AuthResult> => {
  const firebaseAuth = requireAuth();
  return withCleanErrors(async () => {
    const credential = await signInWithEmailAndPassword(firebaseAuth, email, password);
    return authResult(credential.user);
  });
};

export const logout = async (): Promise<void> => {
  const firebaseAuth = requireAuth();
  await withCleanErrors(async () => signOut(firebaseAuth));
};
