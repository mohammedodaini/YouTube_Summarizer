import re
from youtube_transcript_api import YouTubeTranscriptApi

def extract_video_id(url: str) -> str:
    """Extracts the YouTube video ID from various forms of YouTube URLs using Regex."""
    # Matches youtu.be, youtube.com/watch, youtube.com/embed, etc.
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    
    if match:
        return match.group(1)
        
    # Handle the case where the ID is directly provided
    if len(url) == 11 and re.match(r"^[a-zA-Z0-9_-]{11}$", url):
        return url
        
    raise ValueError(f"Could not extract video ID from url: {url}")

def get_transcript(video_url: str) -> str:
    """Fetches the transcript for a given YouTube video URL."""
    try:
        video_id = extract_video_id(video_url)
        # Fetch the transcript, explicitly requesting English.
        # youtube-transcript-api 1.x uses an instance `.fetch()` returning a
        # FetchedTranscript of snippets (each with a `.text` attribute).
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=['en'])

        # Combine the text parts
        transcript_text = " ".join(snippet.text for snippet in fetched)
        
        # Clean up some common artifacts
        transcript_text = transcript_text.replace("\n", " ").replace("  ", " ")
        
        return transcript_text
    except Exception as e:
        raise Exception(f"Failed to fetch English transcript: {str(e)}")
