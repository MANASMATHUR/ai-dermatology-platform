import React, { useState } from 'react';
import { Heart, MessageCircle, Bookmark, Share2 } from 'lucide-react';

interface PostCardProps {
  post: {
    id: string;
    author: string;
    avatar: string;
    timestamp: string;
    type: string;
    content: string;
    tags: string[];
    likes: number;
    comments: number;
    imageBefore?: string;
    imageAfter?: string;
  };
}

export default function PostCard({ post }: PostCardProps) {
  const [liked, setLiked] = useState(false);
  const [saved, setSaved] = useState(false);
  const [likesCount, setLikesCount] = useState(post.likes);

  const handleLike = () => {
    setLiked(!liked);
    setLikesCount(prev => liked ? prev - 1 : prev + 1);
  };

  return (
    <div className="bg-card border border-card-border rounded-3xl p-5 hover-elevate transition-all">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <img src={post.avatar} alt={post.author} className="w-10 h-10 rounded-full object-cover" />
          <div>
            <h4 className="font-medium text-sm">{post.author}</h4>
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span>{post.timestamp}</span>
              <span>•</span>
              <span className="bg-muted px-2 py-0.5 rounded-full">{post.type}</span>
            </div>
          </div>
        </div>
      </div>

      <p className="text-sm leading-relaxed mb-4">{post.content}</p>

      {post.imageBefore && post.imageAfter && (
        <div className="grid grid-cols-2 gap-2 mb-4">
          <div className="relative aspect-square rounded-xl overflow-hidden">
            <div className="absolute top-2 left-2 bg-background/80 backdrop-blur px-2 py-1 rounded text-[10px] font-medium z-10">Before</div>
            <img src={post.imageBefore} alt="Before" className="w-full h-full object-cover" />
          </div>
          <div className="relative aspect-square rounded-xl overflow-hidden">
            <div className="absolute top-2 left-2 bg-background/80 backdrop-blur px-2 py-1 rounded text-[10px] font-medium z-10">After</div>
            <img src={post.imageAfter} alt="After" className="w-full h-full object-cover" />
          </div>
        </div>
      )}

      <div className="flex flex-wrap gap-2 mb-4">
        {post.tags.map(tag => (
          <span key={tag} className="text-xs bg-secondary/10 text-secondary-foreground px-2.5 py-1 rounded-full border border-secondary/20">
            {tag}
          </span>
        ))}
      </div>

      <div className="flex items-center justify-between pt-4 border-t border-border">
        <div className="flex items-center gap-4 text-muted-foreground">
          <button 
            onClick={handleLike}
            className={`flex items-center gap-1.5 text-sm transition-colors ${liked ? 'text-primary' : 'hover:text-foreground'}`}
          >
            <Heart size={18} className={liked ? 'fill-current' : ''} />
            <span>{likesCount}</span>
          </button>
          <button className="flex items-center gap-1.5 text-sm hover:text-foreground transition-colors">
            <MessageCircle size={18} />
            <span>{post.comments}</span>
          </button>
        </div>
        <div className="flex items-center gap-3 text-muted-foreground">
          <button className="hover:text-foreground transition-colors">
            <Share2 size={18} />
          </button>
          <button 
            onClick={() => setSaved(!saved)}
            className={`transition-colors ${saved ? 'text-primary' : 'hover:text-foreground'}`}
          >
            <Bookmark size={18} className={saved ? 'fill-current' : ''} />
          </button>
        </div>
      </div>
    </div>
  );
}
