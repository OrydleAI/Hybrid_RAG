/**
 * Sample TypeScript module for testing Tree-sitter parser.
 * Contains functions, classes, imports, and exports.
 */

import { EventEmitter } from 'events';
import path from 'path';

// Type definitions
export interface User {
    id: string;
    name: string;
    email: string;
}

export type AuthResult = {
    success: boolean;
    user?: User | null;
    error?: string | null;
};

// Constants
const API_BASE_URL = 'https://api.example.com';
const DEFAULT_TIMEOUT = 5000;

/**
 * Authentication service class.
 * Handles user login and session management.
 */
export class AuthService {
    private token: string | null = null;
    private user: User | null = null;

    constructor(private apiUrl: string = API_BASE_URL) { }

    /**
     * Sign in with email and password.
     * @param email - User email
     * @param password - User password
     * @returns Authentication result
     */
    async signIn(email: string, password: string): Promise<AuthResult> {
        try {
            // Simulate API call
            const response = await fetch(`${this.apiUrl}/auth/login`, {
                method: 'POST',
                body: JSON.stringify({ email, password }),
            });

            if (!response.ok) {
                return { success: false, error: 'Invalid credentials' };
            }

            const data = await response.json();
            this.token = data.token;
            this.user = data.user;

            return { success: true, user: this.user };
        } catch (error) {
            return { success: false, error: 'Network error' };
        }
    }

    /**
     * Sign out the current user.
     */
    signOut(): void {
        this.token = null;
        this.user = null;
    }

    /**
     * Check if user is authenticated.
     */
    isAuthenticated(): boolean {
        return this.token !== null;
    }

    /**
     * Get current user.
     */
    getUser(): User | null {
        return this.user;
    }
}

/**
 * Hook-like function for React integration.
 */
export function useAuth(): { user: User | null; signIn: typeof AuthService.prototype.signIn } {
    const service = new AuthService();

    return {
        user: service.getUser(),
        signIn: service.signIn.bind(service),
    };
}

/**
 * Validate email format.
 */
export const validateEmail = (email: string): boolean => {
    const regex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return regex.test(email);
};

// Helper function (not exported)
function formatError(error: unknown): string {
    if (error instanceof Error) {
        return error.message;
    }
    return String(error);
}

// Default export
export default AuthService;
