export interface User {
  id: string;
  email: string;
  full_name?: string;
  avatar_url?: string;
  created_at: string;
}

export interface UserProfile extends User {
  skin_type?: string;
  concerns: string[];
  age?: number;
  gender?: string;
}
